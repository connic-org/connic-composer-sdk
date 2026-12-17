import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, BinaryIO, Literal, NamedTuple

import click
import httpx

if TYPE_CHECKING:
    from .test_schema import TestFile

from . import __version__
from .app_schema import (
    APP_BINARY_EXTENSIONS,
    APP_BUILD_FOLDERS,
    APP_SKIPPED_FOLDERS,
    APP_TEXT_EXTENSIONS,
    MAX_APPS_SIZE,
    AppBuild,
    is_app_source,
)
from .connector_fields import TOOL_OPERATIONS
from .core import RetryOptions, model_choices
from .loader import ProjectLoader
from .migrate import register_migrate_command
from .project_paths import (
    AUDIO_EXTENSIONS,
    PROJECT_DIRECTORIES,
    RETRIEVAL_DIRECTORY,
    contained_source,
    excluded_project_path,
    project_destination,
    retrieval_path_error,
)
from .terminal import escape_terminal_text
from .update_check import (
    CONNIC_PLUGIN_ID,
    PluginInstallation,
    UpdateAction,
    _format_update_message,
    enable_update_reminders,
    get_installed_plugins,
    get_manual_update_status,
    print_update_hint,
    update_sdk,
)
from .workflow import normalize_steps

DEFAULT_API_URL = os.environ.get("CONNIC_API_URL", "https://api.connic.co/v1")
DEFAULT_BASE_URL = os.environ.get("CONNIC_BASE_URL", "https://connic.co")
TEMPLATES_REPO = "connic-org/connic-awesome-agents"
TEMPLATES_ZIP_URL = f"https://github.com/{TEMPLATES_REPO}/archive/refs/heads/main.zip"
SKILL_REPO = "connic-org/connic-skill"
SKILL_ZIP_URL = f"https://github.com/{SKILL_REPO}/archive/refs/heads/main.zip"
SKILL_RELATIVE_PATH = Path("plugins/connic/skills/connic")
SKILL_DESTINATION = Path(".agents/skills/connic")
CLAUDE_SKILL_DESTINATION = Path(".claude/skills/connic")
SKILL_DESTINATIONS = (SKILL_DESTINATION, CLAUDE_SKILL_DESTINATION)
AI_AGENT_SETUP_URL = f"{DEFAULT_BASE_URL.rstrip('/')}/docs/v1/ai-agent-setup"


class _DevUploadResult(NamedTuple):
    status: Literal["ok", "session_ended", "recreate_session", "failed"]
    files_hash: str | None = None
    size_bytes: int = 0
    error: str | None = None
    warnings: tuple[str, ...] = ()


PLUGIN_INSTALLS = (
    (
        "Codex",
        "codex",
        (
            ("codex", "plugin", "marketplace", "add", SKILL_REPO),
            ("codex", "plugin", "add", CONNIC_PLUGIN_ID),
        ),
    ),
    (
        "Claude Code",
        "claude",
        (
            ("claude", "plugin", "marketplace", "add", SKILL_REPO, "--scope", "user"),
            ("claude", "plugin", "install", CONNIC_PLUGIN_ID, "--scope", "user"),
        ),
    ),
)


# =============================================================================
# Output style helpers
# =============================================================================

def _h1(title: str) -> None:
    """Top-of-command banner. Same shape across every CLI subcommand."""
    click.echo()
    click.secho(escape_terminal_text(f"  connic {title}"), fg="cyan", bold=True)
    click.echo("  " + "─" * 30)
    click.echo()


def _step(msg: str) -> None:
    """Announce that a step is starting."""
    click.echo(escape_terminal_text(f"  → {msg}"))


def _ok(msg: str) -> None:
    """Sub-detail under a step: success."""
    click.secho(escape_terminal_text(f"    ✓ {msg}"), fg="green")


def _err(msg: str) -> None:
    """Sub-detail under a step: failure. Always to stderr."""
    click.secho(escape_terminal_text(f"    ✗ {msg}"), fg="red", err=True)


def _warn(msg: str) -> None:
    """Sub-detail under a step: warning."""
    click.secho(escape_terminal_text(f"    ! {msg}"), fg="yellow")


def _info(msg: str) -> None:
    """Sub-detail under a step: neutral info, no glyph."""
    click.echo(escape_terminal_text(f"    {msg}"))


def _select_option(message: str, choices: list[str], default: int = 0) -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()) or os.environ.get("TERM") == "dumb":
        for index, label in enumerate(choices, start=1):
            _info(f"{index}. {label}")
        return click.prompt(f"  {message}", type=click.IntRange(1, len(choices)), default=default + 1) - 1

    import questionary

    question = questionary.select(
        message,
        choices=[questionary.Choice(label, value=index) for index, label in enumerate(choices)],
        default=default,
        qmark="",
        pointer="❯",
        instruction="(↑/↓ to move, Enter to select)",
        style=questionary.Style([
            ("pointer", "fg:ansicyan bold"),
            ("highlighted", "fg:ansicyan bold"),
            ("answer", "fg:ansicyan bold"),
        ]),
    )
    try:
        selected = question.unsafe_ask()
    except (KeyboardInterrupt, EOFError) as exc:
        raise click.Abort() from exc
    if selected is None:
        raise click.Abort()
    return selected


def _done(msg: str = "Done.") -> None:
    """Final line of a successful command."""
    click.echo()
    click.secho(escape_terminal_text(f"  ✓ {msg}"), fg="green", bold=True)
    click.echo()


def _fail_and_exit(msg: str, code: int = 1) -> None:
    """Print an error in the standard format and exit."""
    _err(msg)
    sys.exit(code)


def _response_error_text(resp) -> str:
    try:
        data = resp.json()
    except Exception:
        return resp.text
    if isinstance(data, dict):
        detail = data.get("detail")
        if isinstance(detail, str) and detail:
            return detail
    return resp.text


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _visible_len(s: str) -> int:
    """Length of ``s`` ignoring ANSI color escapes."""
    return len(_ANSI_RE.sub("", s))


def _table(headers: list[str], rows: list[list[str]], indent: int = 4) -> None:
    """Render a unicode-box table that respects ANSI-colored cells."""
    if not rows:
        return
    pad = " " * indent
    widths = [_visible_len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], _visible_len(cell))

    def cell(text: str, w: int) -> str:
        return text + " " * (w - _visible_len(text))

    top = "┬".join("─" * (w + 2) for w in widths)
    mid = "┼".join("─" * (w + 2) for w in widths)
    bot = "┴".join("─" * (w + 2) for w in widths)
    click.echo(f"{pad}┌{top}┐")
    click.echo(f"{pad}│ " + " │ ".join(cell(h, w) for h, w in zip(headers, widths)) + " │")
    click.echo(f"{pad}├{mid}┤")
    for row in rows:
        click.echo(f"{pad}│ " + " │ ".join(cell(c, w) for c, w in zip(row, widths)) + " │")
    click.echo(f"{pad}└{bot}┘")


def _truncate(s: str | None, n: int = 800) -> str:
    """Single-line-friendly trim for a run field body."""
    if not s:
        return ""
    return s if len(s) <= n else s[:n] + " … (truncated)"


def _trace_label(span: dict) -> str:
    """Human label for a span: tool name from metadata if present, else span name."""
    import json

    name = span.get("name") or "span"
    try:
        meta = json.loads(span.get("metadata_json") or "{}")
    except (ValueError, TypeError):
        return name
    tool = meta.get("tool_name") or meta.get("name")
    return tool or name


def _render_trace_tree(traces: list[dict], indent: int) -> None:
    """Render a simple span tree: glyph, label, duration; errors inline on failures."""
    import json

    if not traces:
        return
    valid_ids = {s.get("span_id") for s in traces if s.get("span_id")}
    roots: list[dict] = []
    children: dict[str, list[dict]] = {}
    for s in traces:
        parent = s.get("parent_span_id")
        if parent and parent in valid_ids:
            children.setdefault(parent, []).append(s)
        else:
            roots.append(s)

    def _order(s: dict):
        return (s.get("span_order") or 0, s.get("start_time") or "")

    roots.sort(key=_order)
    for kids in children.values():
        kids.sort(key=_order)

    pad = " " * indent
    seen: set[str] = set()

    def walk(spans: list[dict], depth: int) -> None:
        for s in spans:
            ok = s.get("status") == "ok"
            glyph = click.style("✓", fg="green") if ok else click.style("✗", fg="red")
            line = f"{pad}{'  ' * depth}{glyph} {escape_terminal_text(str(_trace_label(s)))}"
            dur = s.get("duration_ms")
            if dur is not None:
                line += f" ({int(dur)}ms)"
            if not ok:
                try:
                    meta = json.loads(s.get("metadata_json") or "{}")
                except (ValueError, TypeError):
                    meta = {}
                err = meta.get("error") or meta.get("message")
                if err:
                    line += f" — {escape_terminal_text(_truncate(str(err), 160))}"
            click.echo(line)
            sid = s.get("span_id")
            if sid and sid not in seen:
                seen.add(sid)
                walk(children.get(sid, []), depth + 1)

    walk(roots, 0)


def _fetch_failed_run_details(
    client: "httpx.Client", project_id: str, case: dict, limit: int = 3
) -> dict:
    """Fetch input/output/context/error/traces for a failed case's failed runs."""
    run_ids = case.get("agent_run_ids") or []
    passed = case.get("agent_run_passed") or []
    failed_ids = [rid for rid, ok in zip(run_ids, passed) if not ok and rid]

    shown: list[dict] = []
    for rid in failed_ids[:limit]:
        try:
            resp = client.get(f"/projects/{project_id}/runs/{rid}")
        except httpx.HTTPError as e:
            shown.append({"run_id": rid, "fetch_error": str(e)})
            continue
        if resp.status_code != 200:
            shown.append({"run_id": rid, "fetch_error": f"HTTP {resp.status_code}"})
            continue
        run = resp.json()
        shown.append({
            "run_id": rid,
            "input": run.get("input"),
            "output": run.get("output"),
            "error": run.get("error"),
            "run_context": run.get("run_context"),
            "traces": [
                {
                    "name": t.get("name"),
                    "status": t.get("status"),
                    "duration_ms": t.get("duration_ms"),
                    "span_id": t.get("span_id"),
                    "parent_span_id": t.get("parent_span_id"),
                    "span_order": t.get("span_order"),
                    "metadata_json": t.get("metadata_json"),
                }
                for t in (run.get("traces") or [])
                if t.get("type") != "log"
            ],
        })
    return {"total_failed": len(failed_ids), "shown": shown}


# =============================================================================
# File Validation Constants and Helpers
# =============================================================================

# Deploys build app sources; dev sessions build apps locally and upload only apps/<key>.yaml.
APPS_DIRECTORY = "apps"

# Allowed file extensions
ALLOWED_EXTENSIONS = {
    ".py",      # Python scripts
    ".yaml",    # YAML config
    ".txt",     # Text files
    ".json",    # JSON data/schemas
    ".csv",     # CSV data files
    ".md",      # Markdown (prompts, templates)
    ".toml",    # TOML configuration
    ".jsonl",   # JSON Lines data
    *AUDIO_EXTENSIONS,  # Audio, such as a voice connector's hold audio
}

# Maximum total upload size, code and tests/files/ fixtures together.
MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 52,428,800 bytes

# Paths under tests/files/ are treated as opaque fixture content: any
# extension, binary OK. tests/builders/ accepts only .py.
TEST_FILES_PREFIX = "tests/files"
TEST_BUILDERS_PREFIX = "tests/builders"


def _is_under(path: Path, prefix: str) -> bool:
    """True if `path` is at or beneath the slash-joined `prefix`."""
    parts = path.parts
    prefix_parts = tuple(prefix.split("/"))
    return parts[: len(prefix_parts)] == prefix_parts


class _HashingReader:
    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        chunk = self.stream.read(size)
        self.digest.update(chunk)
        return chunk


def _open_project_file(path: Path) -> BinaryIO:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    stream = os.fdopen(os.open(path, flags), "rb")
    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
        stream.close()
        raise OSError(f"Project file is no longer a regular file: {path}")
    return stream


def _bounded_file_size(path: Path, limit: int, *, file_hashes: dict[Path, bytes] | None = None) -> int:
    size = path.stat().st_size
    if size > limit:
        return size
    size = 0
    with (path.open("rb") if file_hashes is None else _open_project_file(path)) as stream:
        reader = _HashingReader(stream)
        while chunk := reader.read(min(64 * 1024, limit - size + 1)):
            size += len(chunk)
            if size > limit:
                break
        if file_hashes is not None and size <= limit:
            file_hashes[path] = reader.digest.digest()
    return size


def _file_signature(file_stat: os.stat_result) -> tuple[int, ...]:
    return (
        file_stat.st_dev, file_stat.st_ino, file_stat.st_mode, file_stat.st_nlink,
        file_stat.st_size, file_stat.st_mtime_ns, file_stat.st_ctime_ns,
    )


def _project_file_state(path: Path) -> tuple[int, ...] | None:
    try:
        return _file_signature(path.lstat())
    except FileNotFoundError:
        return None


def _project_files_changed(file_states: dict[Path, tuple[int, ...] | None]) -> bool:
    return any(_project_file_state(path) != state for path, state in file_states.items())


def _validate_app_files(
    total_size: int,
    *, sources: bool = True,
    file_states: dict[Path, tuple[int, ...] | None] | None = None,
    file_hashes: dict[Path, bytes] | None = None,
) -> tuple[bool, str, list[Path], int]:
    """Validate the app files under apps/, or only apps/<key>.yaml without ``sources``. Returns (is_valid, error, files, size)."""
    apps_dir = Path(APPS_DIRECTORY)
    if file_states is not None:
        file_states[apps_dir] = _project_file_state(apps_dir)
    if apps_dir.is_symlink():
        return False, f"Symbolic links are not allowed: {apps_dir}", [], 0
    if not apps_dir.exists():
        return True, "", [], 0

    files = []
    apps_size = 0
    paths = []
    # Walk instead of rglob so node_modules and build output are never traversed.
    for root, dirnames, filenames in os.walk(apps_dir):
        base = Path(root)
        dirnames[:] = sorted(
            name for name in dirnames if sources and is_app_source((base / name).relative_to(apps_dir).parts)
        )
        paths.extend(base / name for name in dirnames)
        paths.extend(
            base / name for name in sorted(filenames)
            if is_app_source((base / name).relative_to(apps_dir).parts) and (sources or name.endswith(".yaml"))
        )

    for filepath in paths:
        if file_states is not None:
            file_states[filepath] = _project_file_state(filepath)
        if filepath.is_symlink():
            return False, f"Symbolic links are not allowed: {filepath}", [], 0
        if not filepath.is_file():
            continue
        ext = filepath.suffix.lower()
        if ext not in APP_TEXT_EXTENSIONS | APP_BINARY_EXTENSIONS:
            return False, f"{filepath}: File type '{ext or filepath.name}' not allowed in apps/", [], 0
        try:
            limit = min(MAX_UPLOAD_SIZE - total_size - apps_size, MAX_APPS_SIZE - apps_size)
            size = _bounded_file_size(filepath, limit, file_hashes=file_hashes)
        except IOError as e:
            return False, f"Could not read {filepath}: {e}", [], 0
        apps_size += size
        if total_size + apps_size > MAX_UPLOAD_SIZE:
            return False, f"Total file size exceeds {MAX_UPLOAD_SIZE:,} byte limit", [], 0
        if apps_size > MAX_APPS_SIZE:
            return False, f"App sources exceed the {MAX_APPS_SIZE:,} byte limit", [], 0
        files.append(filepath)
    return True, "", files, apps_size


def _validate_project_files(
    *, file_states: dict[Path, tuple[int, ...] | None] | None = None,
    file_hashes: dict[Path, bytes] | None = None,
    include_apps: bool = False,
    app_sources: bool = True,
) -> tuple[bool, str, list[Path]]:
    """
    Validate all project files before packaging.

    Performs basic validation (extension and size checks).
    Full content validation is done server-side. App sources are only
    part of deploy uploads; dev uploads carry apps/<key>.yaml alone.

    Returns:
        Tuple of (is_valid, error_message, list_of_valid_files).
    """
    valid_files = []
    total_size = 0

    for dirname in (*PROJECT_DIRECTORIES, RETRIEVAL_DIRECTORY):
        dirpath = Path(dirname)
        if file_states is not None:
            file_states[dirpath] = _project_file_state(dirpath)
        if dirpath.is_symlink():
            return False, f"Symbolic links are not allowed: {dirpath}", []
        if not dirpath.exists():
            continue

        for filepath in dirpath.rglob("*"):
            if excluded_project_path(filepath):
                continue
            if file_states is not None:
                file_states[filepath] = _project_file_state(filepath)
            if filepath.is_symlink():
                return False, f"Symbolic links are not allowed: {filepath}", []
            if not filepath.is_file():
                continue

            try:
                size = _bounded_file_size(filepath, MAX_UPLOAD_SIZE - total_size, file_hashes=file_hashes)
            except IOError as e:
                return False, f"Could not read {filepath}: {e}", []

            total_size += size
            if total_size > MAX_UPLOAD_SIZE:
                return False, f"Total file size exceeds {MAX_UPLOAD_SIZE:,} byte limit", []

            # tests/files/<...>: opaque test fixture, any extension/binary.
            if _is_under(filepath, TEST_FILES_PREFIX):
                valid_files.append(filepath)
                continue

            if _is_under(filepath, RETRIEVAL_DIRECTORY):
                if error := retrieval_path_error(filepath.relative_to(RETRIEVAL_DIRECTORY)):
                    return False, f"{filepath}: {error}", []
                valid_files.append(filepath)
                continue

            # tests/builders/<...>: must be Python source.
            if _is_under(filepath, TEST_BUILDERS_PREFIX):
                if filepath.suffix != ".py":
                    return False, (
                        f"{filepath}: only .py files are allowed under "
                        f"{TEST_BUILDERS_PREFIX}/"
                    ), []
                valid_files.append(filepath)
                continue

            ext = filepath.suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                return False, f"{filepath}: File type '{ext}' not allowed. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}", []

            valid_files.append(filepath)

    # Check requirements.txt
    req_file = Path("requirements.txt")
    if file_states is not None:
        file_states[req_file] = _project_file_state(req_file)
    if req_file.is_symlink():
        return False, f"Symbolic links are not allowed: {req_file}", []
    if req_file.exists():
        try:
            size = _bounded_file_size(req_file, MAX_UPLOAD_SIZE - total_size, file_hashes=file_hashes)
            total_size += size
            if total_size > MAX_UPLOAD_SIZE:
                return False, f"Total file size exceeds {MAX_UPLOAD_SIZE:,} byte limit", []
            valid_files.append(req_file)
        except IOError as e:
            return False, f"Could not read requirements.txt: {e}", []

    if include_apps:
        is_valid, error, app_files, _ = _validate_app_files(
            total_size, sources=app_sources, file_states=file_states, file_hashes=file_hashes,
        )
        if not is_valid:
            return False, error, []
        valid_files.extend(app_files)

    for filepath in valid_files:
        try:
            file_stat = filepath.lstat()
        except OSError as e:
            return False, f"Could not inspect {filepath}: {e}", []
        if file_stat.st_nlink > 1:
            return False, f"Hard links are not allowed: {filepath}", []

    return True, "", valid_files


def _package_project_files(*, include_apps: bool = False, app_sources: bool = True) -> tuple[bytes, list[Path]]:
    import io
    import tarfile

    while True:
        file_states: dict[Path, tuple[int, ...] | None] = {}
        file_hashes: dict[Path, bytes] = {}
        try:
            is_valid, error, valid_files = _validate_project_files(
                file_states=file_states, file_hashes=file_hashes, include_apps=include_apps, app_sources=app_sources,
            )
            if _project_files_changed(file_states):
                continue
            if not is_valid:
                raise ValueError(f"File validation failed: {error}")

            buffer = io.BytesIO()
            changed = False
            with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
                for filepath in valid_files:
                    with _open_project_file(filepath) as stream:
                        info = tar.gettarinfo(str(filepath), arcname=str(filepath), fileobj=stream)
                        file_stat = filepath.lstat()
                        if (
                            not info.isreg() or info.size != file_stat.st_size
                            or _file_signature(file_stat) != file_states[filepath]
                            or not os.path.samestat(os.fstat(stream.fileno()), file_stat)
                        ):
                            changed = True
                            break
                        info.mode = file_stat.st_mode & 0o7777
                        reader = _HashingReader(stream)
                        tar.addfile(info, reader)
                        if reader.digest.digest() != file_hashes[filepath]:
                            changed = True
                            break

            if changed or _project_files_changed(file_states):
                continue
            current_states: dict[Path, tuple[int, ...] | None] = {}
            current_hashes: dict[Path, bytes] = {}
            is_valid, _, _ = _validate_project_files(
                file_states=current_states, file_hashes=current_hashes, include_apps=include_apps, app_sources=app_sources,
            )
            if (
                not is_valid or current_states != file_states or current_hashes != file_hashes
                or _project_files_changed(current_states)
            ):
                continue
            tar_data = buffer.getvalue()
            if len(tar_data) > MAX_UPLOAD_SIZE:
                raise ValueError(f"Package size ({len(tar_data):,} bytes) exceeds {MAX_UPLOAD_SIZE:,} byte limit")
            return tar_data, valid_files
        except (OSError, tarfile.TarError) as exc:
            if _project_files_changed(file_states):
                continue
            raise ValueError(f"Failed to package files: {exc}") from exc


def _apply_update_action(action: UpdateAction | None) -> bool:
    if action in {UpdateAction.BOTH, UpdateAction.SKILL}:
        if not _update_skill_installations():
            _fail_and_exit("Could not update every installed connic skill or plugin.")

    if action in {UpdateAction.BOTH, UpdateAction.SDK}:
        _step("Updating the connic SDK...")
        if not update_sdk():
            _fail_and_exit("Could not update the connic SDK. Run `pip install --upgrade connic-composer-sdk`.")
        _ok("SDK updated")
        return True

    return False


@click.group()
@click.version_option(version=__version__, prog_name="connic")
@click.pass_context
def main(ctx: click.Context):
    """connic composer SDK - Build agents with code."""
    if ctx.invoked_subcommand in {"skill", "update", "plan"}:
        return

    action = print_update_hint()
    if _apply_update_action(action):
        _done("SDK updated. Run your command again.")
        ctx.exit(0)


def _write_essential_files(base_path: Path, quiet: bool = False):
    """Write files that are always created during project init."""

    # .gitignore
    gitignore = project_destination(base_path / ".gitignore", base_path)
    if not gitignore.exists():
        gitignore.write_text('''# connic
.connic

# Python
venv/
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
*.egg-info/
dist/
build/

# Environment
.env
.env.local

# IDE
.idea/
.vscode/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db
''')

    # requirements.txt
    requirements = project_destination(base_path / "requirements.txt", base_path)
    if not requirements.exists():
        requirements.write_text('''# Add your tool dependencies below
# httpx>=0.25.0  # For async HTTP requests
# pandas>=2.0.0  # For data processing
''')

    # README.md
    readme = project_destination(base_path / "README.md", base_path)
    if not readme.exists():
        readme.write_text('''# connic Agent Project

This project contains AI agents built with the connic composer SDK.

## Structure

```
├── agents/       # Agent YAML configurations (subfolders supported)
├── tools/        # Python tool modules
├── middleware/    # Optional middleware for agents
├── schemas/      # Output schemas for structured responses
└── requirements.txt
```

## Getting Started

1. Create your first agent anywhere under `agents/`:
   ```yaml
   version: "1.0"
   name: my-agent
   type: llm
   model: connic/glm-5.2
   description: "My first agent"
   system_prompt: |
     You are a helpful assistant.
   ```

2. Optionally add tools in `tools/` and reference them in your agent config.

3. Validate your project:
   ```bash
   connic lint
   ```

4. Run `connic dev` to choose a reusable environment or a quick test with hot reload.

5. Connect your repository to connic and push to deploy, or run `connic deploy`
   to choose an environment and confirm the deployment.

## Documentation

See the [connic composer docs]({base_url}/docs/v1/build/project-structure) for:
- [Agent Configuration]({base_url}/docs/v1/build/agent-configuration)
- [Writing Tools]({base_url}/docs/v1/build/tools)
- [Middleware]({base_url}/docs/v1/build/middleware)
'''.format(base_url=DEFAULT_BASE_URL))

    # Output (skip when quiet=True, e.g. when init used templates)
    if not quiet:
        _step("Created essential files:")
        _info(".gitignore")
        _info("requirements.txt")
        _info("README.md")
        _step("Next steps:")
        _info("1. Create your first agent anywhere under agents/")
        _info("2. Run `connic lint` to validate your project")
        _info("3. Push to your connected repository to deploy")
        _done(f"Initialized connic project in {base_path.resolve()}")


def _fetch_templates_from_github() -> Path | None:
    """Download repo zip and extract. Returns path to extracted dir or None."""
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            r = client.get(TEMPLATES_ZIP_URL)
            r.raise_for_status()
            zip_bytes = r.content
    except Exception as e:
        click.echo(f"Could not fetch templates from GitHub: {e}", err=True)
        return None
    try:
        tmp = tempfile.mkdtemp()
        zip_path = Path(tmp) / "templates.zip"
        zip_path.write_bytes(zip_bytes)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)
        # Extract creates connic-awesome-agents-main/
        extracted = Path(tmp) / "connic-awesome-agents-main"
        if not extracted.exists():
            return None
        return extracted
    except Exception as e:
        click.echo(f"Could not extract templates: {e}", err=True)
        return None


def _fetch_skill_from_github() -> Path | None:
    """Download connic-skill and return the skill directory."""
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            r = client.get(SKILL_ZIP_URL)
            r.raise_for_status()
            zip_bytes = r.content
    except Exception as e:
        click.echo(f"Could not fetch skill from GitHub: {e}", err=True)
        return None
    try:
        tmp = tempfile.mkdtemp()
        zip_path = Path(tmp) / "connic-skill.zip"
        zip_path.write_bytes(zip_bytes)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)
        skill_dir = Path(tmp) / "connic-skill-main" / SKILL_RELATIVE_PATH
        if not skill_dir.exists():
            return None
        return skill_dir
    except Exception as e:
        click.echo(f"Could not extract skill: {e}", err=True)
        return None


def _install_skill(source: Path, destination: Path = SKILL_DESTINATION, *, base_path: Path = Path(".")) -> None:
    """Replace the project-local connic skill with source contents."""
    project_destination(destination, base_path)
    for path in source.rglob("*"):
        contained_source(path, source)
        if path.is_symlink():
            raise ValueError(f"Symbolic links are not allowed: {path}")
    if destination.is_file():
        destination.unlink()
    elif destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)


def _install_skill_from_github(base_path: Path = Path(".")) -> None:
    _step("Fetching the connic skill from GitHub...")
    source = _fetch_skill_from_github()
    if not source:
        _fail_and_exit("Could not fetch the connic skill. Try again from a networked environment.")
    _ok("Fetched")

    for relative_destination in SKILL_DESTINATIONS:
        destination = base_path / relative_destination
        _step(f"Installing to {destination.as_posix()}...")
        _install_skill(source, destination, base_path=base_path)
        _ok("Installed")


def _run_plugin_update(
    label: str,
    command: tuple[str, ...],
    *,
    cwd: Path | None = None,
    expect_json: bool = False,
) -> bool:
    _step(f"Updating {label}...")
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            cwd=cwd,
        )
    except OSError as e:
        _warn(f"Could not run {' '.join(command)}: {e}")
        return False

    if result.returncode == 0 and not expect_json:
        _ok("Updated")
        return True
    if result.returncode == 0:
        try:
            response = json.loads(result.stdout)
        except (TypeError, ValueError):
            response = None
        if isinstance(response, dict) and not response.get("errors"):
            _ok("Updated")
            return True

    _warn(f"Update failed. Run `{' '.join(command)}` manually.")
    return False


def _update_installed_plugins(
    installations: tuple[PluginInstallation, ...],
    check_failures: tuple[str, ...],
) -> bool:
    succeeded = not check_failures
    for label in check_failures:
        _warn(f"Could not check the installed connic plugin for {label}.")

    if any(installation.executable == "codex" for installation in installations):
        succeeded = _run_plugin_update(
            "the Codex plugin",
            ("codex", "plugin", "marketplace", "upgrade", "connic", "--json"),
            expect_json=True,
        ) and succeeded

    claude_installations = tuple(
        installation
        for installation in installations
        if installation.executable == "claude"
    )
    if not claude_installations:
        return succeeded

    marketplace_updated = _run_plugin_update(
        "the Claude Code marketplace",
        ("claude", "plugin", "marketplace", "update", "connic"),
    )
    succeeded = marketplace_updated and succeeded
    if not marketplace_updated:
        return False

    for installation in claude_installations:
        if installation.scope is None:
            _warn("Could not update a Claude Code plugin with an unknown scope.")
            succeeded = False
            continue

        cwd = None
        if installation.scope in {"project", "local"}:
            cwd = installation.project_path
            if cwd is None or not cwd.is_dir():
                _warn(
                    f"Could not update {installation.label}: its project path is unavailable."
                )
                succeeded = False
                continue

        command = (
            "claude",
            "plugin",
            "update",
            CONNIC_PLUGIN_ID,
            "--scope",
            installation.scope,
        )
        succeeded = _run_plugin_update(installation.label, command, cwd=cwd) and succeeded
    return succeeded


def _update_skill_installations(base_path: Path = Path(".")) -> bool:
    destinations = tuple(
        base_path / destination
        for destination in SKILL_DESTINATIONS
        if (base_path / destination / "SKILL.md").is_file()
    )
    if destinations:
        _step("Fetching the connic skill from GitHub...")
        source = _fetch_skill_from_github()
        if not source:
            _warn("Could not fetch the connic skill from GitHub.")
            return False
        _ok("Fetched")
        for destination in destinations:
            _step(f"Updating {destination.as_posix()}...")
            _install_skill(source, destination, base_path=base_path)
            _ok("Updated")

    installations, check_failures = get_installed_plugins()
    plugins_updated = _update_installed_plugins(installations, check_failures)
    if not destinations and not installations and not check_failures:
        _info("No installed connic skills or plugins found")
    return plugins_updated


def _can_prompt_for_plugins() -> bool:
    return sys.stdin.isatty() and sys.stderr.isatty()


def _plugin_is_installed(executable: str) -> bool:
    try:
        result = subprocess.run(
            [executable, "plugin", "list", "--json"],
            check=False,
            capture_output=True,
            text=True,
        )
        data = json.loads(result.stdout) if result.returncode == 0 else []
    except (OSError, ValueError, TypeError):
        return False

    plugins = data.get("installed", []) if isinstance(data, dict) else data
    if not isinstance(plugins, list):
        return False

    for plugin in plugins:
        if not isinstance(plugin, dict):
            continue
        if (plugin.get("pluginId") or plugin.get("id")) != CONNIC_PLUGIN_ID:
            continue
        if executable == "claude":
            if plugin.get("scope") == "user" and plugin.get("enabled", True) is not False:
                return True
            continue
        return True
    return False


def _install_plugin_for_client(label: str, commands: tuple[tuple[str, ...], ...]) -> None:
    _step(f"Installing the connic plugin for {label}...")
    try:
        subprocess.run(commands[0], check=False)
        result = subprocess.run(commands[1], check=False)
    except OSError as e:
        _warn(f"Could not run {label}: {e}")
        result = None

    if result is not None and result.returncode == 0:
        _ok(f"Installed for {label}")
        return

    _warn(f"The {label} plugin install did not complete. Run these commands manually:")
    for command in commands:
        _info(" ".join(command))


def _offer_plugin_installs() -> None:
    detected = [setup for setup in PLUGIN_INSTALLS if shutil.which(setup[1])]

    if _can_prompt_for_plugins():
        for label, executable, commands in detected:
            if _plugin_is_installed(executable):
                _info(f"connic plugin is already installed for {label}")
                continue
            if click.confirm(
                f"  {label} detected. Install the connic plugin (skill + MCP)?",
                default=False,
            ):
                _install_plugin_for_client(label, commands)

    _info(f"Coding agent setup: {AI_AGENT_SETUP_URL}")


def _template_files(template_src: Path, base_path: Path, template_id: str):
    for subdir in (*PROJECT_DIRECTORIES, RETRIEVAL_DIRECTORY, APPS_DIRECTORY):
        src_dir = template_src / subdir
        dst_dir = project_destination(base_path / subdir, base_path)
        if src_dir.exists():
            contained_source(src_dir, template_src)
            yield src_dir, dst_dir
            for f in src_dir.rglob("*"):
                relative_path = f.relative_to(src_dir)
                if subdir == APPS_DIRECTORY:
                    # Dependencies and build output stay behind; .npmrc and other dotfiles come along.
                    parts = relative_path.parts
                    skipped = any(part in APP_SKIPPED_FOLDERS for part in parts) or (
                        len(parts) > 2 and parts[1] in APP_BUILD_FOLDERS
                    )
                else:
                    skipped = f.name.startswith("_") and not (subdir == "agents" and f.name == "_defaults.yaml")
                if not f.is_file() or skipped:
                    continue
                source = contained_source(f, template_src)
                destination = project_destination(
                    dst_dir / template_id / relative_path if subdir == "agents" else dst_dir / relative_path,
                    base_path,
                )
                yield source, destination


def _check_template_destinations(base_path: Path, templates: list[tuple[str, Path]]) -> None:
    planned: dict[Path, Path] = {}
    for tid, template_dir in templates:
        for source, destination in _template_files(template_dir, base_path, tid):
            previous = planned.get(destination, destination)
            if previous.exists():
                if previous.is_dir() and source.is_dir():
                    continue
                if previous.is_file() and source.is_file() and previous.read_bytes() == source.read_bytes():
                    continue
                _fail_and_exit(f"Cannot add template '{tid}': {destination} already exists with different contents.")
            planned[destination] = source

    for parent in {folder for destination in planned for folder in destination.parents}:
        if planned.get(parent, parent).is_file():
            _fail_and_exit(f"Cannot add templates: {parent} is a file but must be a directory.")


def _merge_template_into_project(
    template_src: Path,
    base_path: Path,
    requirements_lines: list[str],
    template_id: str,
) -> str | None:
    """Copy template files, collect requirements and return the template README if present."""
    for source, destination in _template_files(template_src, base_path, template_id):
        if source.is_dir():
            destination.mkdir(exist_ok=True)
        elif not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as target:
                target.write(source.read_bytes())
    req_file = template_src / "requirements.txt"
    if req_file.exists():
        requirements_lines.extend(contained_source(req_file, template_src).read_text().strip().splitlines())
    readme_file = template_src / "README.md"
    if readme_file.exists():
        return contained_source(readme_file, template_src).read_text().strip()
    return None


def _write_merged_requirements(base_path: Path, lines: list[str]) -> None:
    """Append missing template dependencies without rewriting the project's requirements."""
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    def key(line: str) -> str:
        try:
            return canonicalize_name(Requirement(line.partition("#")[0]).name)
        except InvalidRequirement:
            return line.strip()

    path = project_destination(base_path / "requirements.txt", base_path)
    existing = path.read_text() if path.exists() else ""
    existing_packages = {key(line) for line in existing.splitlines()}
    seen = set()
    unique = []
    for line in lines:
        stripped = line.strip()
        if existing_packages and key(stripped) in existing_packages:
            continue
        package = stripped
        if not stripped.startswith("#"):
            package = stripped.split("#")[0].strip().split("==")[0].split(">=")[0].split("<=")[0]
        if package and package not in seen:
            seen.add(package)
            unique.append(line)
    if unique:
        with path.open("a") as requirements:
            if existing and not existing.endswith("\n"):
                requirements.write("\n")
            requirements.write("\n".join(unique) + "\n")


def _append_template_readmes(base_path: Path, template_readmes: list[str]) -> None:
    """Append template README content to the project README."""
    readme = project_destination(base_path / "README.md", base_path)
    if not readme.exists():
        return
    existing = readme.read_text()

    sections = []
    for content in template_readmes:
        lines = content.strip().splitlines()
        if not lines:
            continue
        heading = lines[0].lstrip("# ").strip()
        body = "\n".join(lines[1:]).strip()
        sections.append(f"## {heading}\n\n{body}")

    if sections:
        separator = "\n\n---\n\n"
        readme.write_text(existing.rstrip() + separator + separator.join(sections) + "\n")


@main.command()
@click.argument("name", required=False, default=".")
@click.option(
    "--templates",
    "-t",
    default=None,
    help="Comma-separated template names (e.g., invoice,support). Browse at connic.co/marketplace/agent-templates",
)
@click.option(
    "--skill",
    is_flag=True,
    help="Install the connic skill and offer full plugins for detected Codex and Claude Code clients",
)
def init(name: str, templates: str | None, skill: bool):
    """Initialize a new connic project.

    Creates the project structure. Use --templates to add agent templates from
    connic-awesome-agents. Use --skill to install the connic skill and optionally
    the full plugin for detected coding clients. Without --templates, creates a
    clean scaffold only.

    Examples:
        connic init                                # Clean project, no examples
        connic init my-project                     # Clean project in new directory
        connic init my-project --skill             # Clean project with connic skill
        connic init . --templates=invoice          # Project with invoice template
        connic init app --templates=invoice --skill
    """
    _h1("Init")

    base_path = Path(name)

    if name != "." and base_path.exists():
        _fail_and_exit(f"Directory '{name}' already exists.")

    try:
        directories = [
            project_destination(base_path / path, base_path)
            for path in ("agents", "tools", "middleware", "schemas")
        ]
        for directory in directories:
            if directory.exists() and not directory.is_dir():
                _fail_and_exit(f"Cannot initialize project: {directory} must be a directory.")
        for filename in (".gitignore", "requirements.txt", "README.md"):
            path = project_destination(base_path / filename, base_path)
            if path.exists() and not path.is_file():
                _fail_and_exit(f"Cannot initialize project: {path} must be a file.")
    except ValueError as exc:
        _fail_and_exit(str(exc))

    if templates:
        template_ids = [t.strip().lower() for t in templates.split(",") if t.strip()]
        if not template_ids:
            _fail_and_exit("No valid template names provided.")
        if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", tid) for tid in template_ids):
            _fail_and_exit("Template names must be bare names containing letters, numbers, underscores, or hyphens.")

        _step("Fetching templates from connic-awesome-agents...")
        extracted = _fetch_templates_from_github()
        if not extracted:
            _fail_and_exit("Could not fetch templates. Try again.")
        _ok("Fetched")

        template_dirs = []
        for tid in template_ids:
            template_dir = contained_source(extracted / tid, extracted)
            if not template_dir.is_dir():
                _fail_and_exit(f"Template '{tid}' not found in connic-awesome-agents")
            template_dirs.append((tid, template_dir))
        _check_template_destinations(base_path, template_dirs)

    if name != ".":
        base_path.mkdir(parents=True)
        _step(f"Created directory: {name}")

    _step("Creating project structure...")
    for directory in directories:
        directory.mkdir(exist_ok=True)
    _ok("agents/, tools/, middleware/, schemas/")

    if templates:
        _step("Merging templates...")
        requirements_lines = []
        template_readmes: list[str] = []
        for tid, template_dir in template_dirs:
            readme_content = _merge_template_into_project(template_dir, base_path, requirements_lines, tid)
            if readme_content:
                template_readmes.append(readme_content)
            _ok(f"Added template: {tid}")

        if requirements_lines:
            _write_merged_requirements(base_path, requirements_lines)
        _write_essential_files(base_path, quiet=True)

        if template_readmes:
            _append_template_readmes(base_path, template_readmes)

        if skill:
            _install_skill_from_github(base_path)
            _offer_plugin_installs()

        _step("Next steps:")
        _info("1. Run `connic lint` to validate your project")
        _info("2. Run `connic dev` to choose a dev environment with hot reload")
        _info("3. Run `connic deploy` when ready")
        _done(f"Initialized with templates: {', '.join(template_ids)}")
        return

    # No templates: create clean project only (no example files)
    _write_essential_files(base_path, quiet=skill)
    if skill:
        _install_skill_from_github(base_path)
        _offer_plugin_installs()
        _step("Next steps:")
        _info("1. Create your first agent anywhere under agents/")
        _info("2. Run `connic lint` to validate your project")
        _info("3. Push to your connected repository to deploy")
        _done(f"Initialized connic project in {base_path.resolve()}")


@main.command()
def skill():
    """Install the connic skill and offer plugins for detected coding clients."""
    _h1("Skill")

    _install_skill_from_github()
    _offer_plugin_installs()
    _done("connic skill is ready.")


def _require_complete_update_check(status) -> None:
    if status.check_complete:
        return

    unavailable = []
    if not status.sdk_check_succeeded:
        unavailable.append("SDK")
    if status.installed_skill_paths and not status.skill_check_succeeded:
        unavailable.append("installed skill")
    if status.installed_plugins and not status.plugin_check_succeeded:
        unavailable.append("installed plugin")
    unavailable.extend(f"{label} plugin" for label in status.client_check_failures)
    _fail_and_exit(
        f"Could not check for {' and '.join(unavailable)} updates. "
        "Check your network connection and try again."
    )


def _report_current_versions(status) -> None:
    if status.installed_skill_paths or status.installed_plugins:
        _ok("SDK and detected connic skill/plugin installations are up to date")
    else:
        _ok("SDK is up to date; no installed connic skill or plugin was detected")


@main.command()
@click.option("--check", is_flag=True, help="Check for updates without installing them")
@click.option("--sdk", "sdk_only", is_flag=True, help="Update only the connic SDK")
@click.option(
    "--skill",
    "skill_only",
    is_flag=True,
    help="Update only installed connic skills and client plugins",
)
@click.option(
    "--enable-reminders",
    is_flag=True,
    help="Show automatic update reminders again",
)
def update(check: bool, sdk_only: bool, skill_only: bool, enable_reminders: bool):
    """Check for or install SDK, skill, and client-plugin updates."""
    _h1("Update")

    if check and (sdk_only or skill_only):
        _fail_and_exit("--check cannot be combined with --sdk or --skill.")

    if enable_reminders:
        enable_update_reminders()
        _ok("Automatic update reminders enabled")
        if os.environ.get("CONNIC_NO_UPDATE_CHECK"):
            _warn("CONNIC_NO_UPDATE_CHECK still disables update checks while it is set.")
        if not check and not sdk_only and not skill_only:
            _done("Update reminders are enabled.")
            return

    if check:
        status = get_manual_update_status()
        if status is None:
            _warn("Update checks are disabled by CONNIC_NO_UPDATE_CHECK.")
        else:
            _require_complete_update_check(status)
            if status.has_updates:
                click.echo(_format_update_message(status))
            else:
                _report_current_versions(status)
        _done("Update check complete.")
        return

    if sdk_only or skill_only:
        if sdk_only and skill_only:
            action = UpdateAction.BOTH
        elif sdk_only:
            action = UpdateAction.SDK
        else:
            action = UpdateAction.SKILL
    else:
        status = get_manual_update_status()
        if status is None:
            _warn("Update checks are disabled by CONNIC_NO_UPDATE_CHECK.")
            _done("No updates installed.")
            return
        _require_complete_update_check(status)
        action = status.action
        if action == UpdateAction.NONE:
            _report_current_versions(status)
            _done("No updates needed.")
            return

    _apply_update_action(action)
    _done("Updates complete.")


def _workflow_step_label(step: dict) -> str:
    if "choose" in step:
        return "choose(" + " | ".join(_workflow_step_label(branch) for branch in step["choose"]) + ")"
    if "stop" in step:
        return f"stop [if: {step['stop']['condition']}]"
    if "decide" in step:
        spec = step["decide"]
        label = "decide " + (spec if isinstance(spec, str) else spec.get("by", "inline"))
    else:
        label = step["agent"]
    if "id" in step:
        label += f" [id: {step['id']}]"
    if "condition" in step:
        label += f" [if: {step['condition']}]"
    return label


def _run_lint(verbose: bool = False, quiet: bool = False, project_root: str = ".") -> bool:
    """Run project validation. Returns True on success, False on failure.

    Args:
        verbose: Show extra detail per agent.
        quiet:   Suppress per-agent output (used by deploy for a compact pre-flight check).
    """
    errors: list[str] = []

    try:
        loader = ProjectLoader(project_root, validation_only=True)
    except Exception as e:
        _err(str(e))
        return False

    # Discover tools
    if not quiet:
        _step("Discovering tools...")
    try:
        tools = loader.discover_tools()
        errors.extend(loader._load_errors)
        loader._load_errors.clear()
        total_tools = sum(len(funcs) for funcs in tools.values())
        if not quiet:
            if tools:
                _ok(f"{total_tools} tool(s) in {len(tools)} module(s)")
                for module, functions in sorted(tools.items()):
                    if verbose:
                        _info(f"{module}:")
                        for func in functions:
                            _info(f"  - {func}")
                    else:
                        _info(f"{module}: {', '.join(functions)}")
            else:
                _info("No tools found in tools/ directory")
    except FileNotFoundError:
        if not quiet:
            _info("No tools/ directory found")
        tools = {}

    # Discover middlewares
    if not quiet:
        _step("Discovering middlewares...")
    try:
        middlewares = loader.discover_middlewares()
        loader._load_errors.clear()  # middleware errors are non-fatal
        if not quiet:
            if middlewares:
                _ok(f"middlewares for {len(middlewares)} agent(s)")
                for agent_name, hooks in sorted(middlewares.items()):
                    _info(f"{agent_name}: {', '.join(hooks)}")
            else:
                _info("No middlewares found in middleware/ directory")
    except FileNotFoundError:
        if not quiet:
            _info("No middleware/ directory found")
        middlewares = {}

    # Discover tool hooks
    if not quiet:
        _step("Discovering tool hooks...")
    try:
        tool_hooks = loader.discover_tool_hooks()
        loader._load_errors.clear()  # hook errors are non-fatal
        if not quiet:
            if tool_hooks:
                _ok(f"hooks for {len(tool_hooks)} agent(s)")
                for agent_name, available in sorted(tool_hooks.items()):
                    _info(f"{agent_name}: {', '.join(available)}")
            else:
                _info("No hooks found in hooks/ directory")
    except FileNotFoundError:
        if not quiet:
            _info("No hooks/ directory found")
        tool_hooks = {}

    # Load agents
    if not quiet:
        _step("Loading agents...")
    try:
        agents = loader.load_agents()
        errors.extend(loader._load_errors)
        loader._load_errors.clear()
        api_spec_warnings = list(loader._api_spec_warnings)
        loader._api_spec_warnings.clear()
        connector_tool_warnings = list(dict.fromkeys(loader._connector_tool_warnings))
        loader._connector_tool_warnings.clear()
    except FileNotFoundError as e:
        _err(str(e))
        _info("Run `connic init` to create a sample project.")
        return False

    if not agents and not errors:
        _err("No agents found in agents/")
        _info("Run `connic init` to create a sample project.")
        return False

    # Validate each agent
    loaded_agent_names = {a.config.name for a in agents}
    deprecation_warnings: list[str] = []
    for agent in agents:
        config = agent.config

        if config.approval and config.approval.tools:
            deprecation_warnings.append(
                f"{config.source_path}: approval.tools is deprecated. Use guardrails.tools or run connic lint --fix."
            )
        if config.reasoning_budget is not None:
            location = config.source_path or config.name
            deprecation_warnings.append(
                f"{location}: reasoning_budget is deprecated and only works with legacy models; "
                "use reasoning_effort instead."
            )
        if config.uses_legacy_access():
            location = config.source_path or config.name
            import yaml as _yaml

            from .lint_fix import access_replacement

            replacement = _yaml.safe_dump({"access": access_replacement(config)}, sort_keys=False).rstrip()
            deprecation_warnings.append(
                f"{location}: database, retrieval and files are deprecated; replace them with:\n{replacement}"
            )
        for server in config.mcp_servers:
            if server.oauth:
                location = config.source_path or config.name
                deprecation_warnings.append(
                    f"{location}: mcp_servers '{server.name}': oauth is deprecated; replace it with:\n"
                    f"credential:\n  name: {server.oauth.app}\n  user: {server.oauth.user}"
                    + ("\n  connect_tool: true" if server.oauth.connect_tool else "")
                )

    for warning in deprecation_warnings:
        first, *rest = warning.split("\n")
        _warn(first)
        for line in rest:
            _info(f"  {line}")

    # Load connectors
    if not quiet:
        _step("Loading connectors...")
    connectors = loader.load_connectors(agents)
    errors.extend(loader._load_errors)
    loader._load_errors.clear()
    for key, connector in connectors.items():
        for warning in connector.deprecations():
            first, *rest = warning.split("\n")
            _warn(f"connectors/{key}.yaml: {first}")
            for line in rest:
                _info(line)
    for warning in loader._connector_warnings:
        _warn(warning)
    loader._connector_warnings.clear()
    if not quiet:
        if connectors:
            _ok(f"{len(connectors)} connector(s) loaded")
            for key, connector in connectors.items():
                specs = [spec for _, spec in connector.specs()]
                entries = [
                    f"{section}: {', '.join(names)}"
                    for section in ("triggers", "results", "calls", "actions")
                    if (names := sorted({entry["agent"] for spec in specs for entry in spec[section]}))
                ]
                linked = f" → {'; '.join(entries)}" if entries else ""
                environments = f" [{', '.join(connector.environments)}]" if connector.environments else ""
                _info(f"{key}: {connector.type}{linked}{environments}")
        elif not loader.connectors_dir.exists():
            _info("No connectors/ directory found")

    # Load apps
    if not quiet:
        _step("Loading apps...")
    apps = loader.load_apps(connectors, agents=agents)
    errors.extend(loader._load_errors)
    loader._load_errors.clear()
    if not quiet:
        if apps:
            _ok(f"{len(apps)} app(s) loaded")
            for key, app in apps.items():
                modes = sorted({spec["auth"].mode if spec["auth"] else "dashboard sign-in" for _, spec in app.specs()})
                environments = f" [{', '.join(app.environments)}]" if app.environments else ""
                served = f"apps/{key}/{app.build.output}" if app.build else "instances only"
                _info(f"{key}: {'/'.join(modes)} → {served}{environments}")
        elif not loader.apps_dir.exists():
            _info("No apps/ directory found")

    # Check test suites
    if not quiet:
        _step("Checking test suites...")
    suite_count, suite_errors = _test_suite_errors(loader.project_root, loaded_agent_names)
    errors.extend(suite_errors)
    if not quiet:
        if suite_count:
            _ok(f"{suite_count} test suite(s) found")
        else:
            _info("No test suites found in tests/ directory")

    if quiet:
        if errors:
            for err in errors:
                _err(err)
            return False
        if api_spec_warnings:
            _info(f"{len(api_spec_warnings)} API spec tool ref(s) skipped (validated at deploy time)")
        if connector_tool_warnings:
            _info(f"{len(connector_tool_warnings)} connector tool ref(s) for connectors outside connectors/ (validated at deploy time)")
        agent_names = [a.config.name for a in agents]
        connector_summary = f", {len(connectors)} connector(s)" if connectors else ""
        app_summary = f", {len(apps)} app(s)" if apps else ""
        _ok(f"Lint passed: {len(agents)} agent(s) validated ({', '.join(agent_names)}){connector_summary}{app_summary}")
        return True

    # Verbose output: print per-agent boxes
    _ok(f"{len(agents)} agent(s) loaded")
    click.echo()

    for agent in agents:
        config = agent.config
        agent_type = config.type.value if hasattr(config.type, 'value') else str(config.type)
        type_label = {"llm": "🧠 LLM", "sequential": "🔗 Workflow", "workflow": "🔗 Workflow", "tool": "🔧 Tool"}.get(agent_type, agent_type)

        click.echo(escape_terminal_text(f"  ┌─ {config.name} [{type_label}]"))
        if config.source_path:
            click.echo(escape_terminal_text(f"  │  Path: {config.source_path}"))
        click.echo(escape_terminal_text(f"  │  Description: {config.description}"))

        if agent_type == "llm":
            for model, condition in model_choices(config.model):
                condition_suffix = f" [if: {condition}]" if condition else ""
                click.echo(escape_terminal_text(f"  │  Model: {model}{condition_suffix}"))
            if config.fallback_model:
                click.echo(escape_terminal_text(f"  │  Fallback Model: {config.fallback_model}"))
            if verbose:
                click.echo(f"  │  Temperature: {config.temperature}")
        elif agent_type in ("workflow", "sequential"):
            for index, step in enumerate(normalize_steps(config.steps or config.agents), 1):
                click.echo(escape_terminal_text(f"  │  Step {index}: {_workflow_step_label(step)}"))
        elif agent_type == "tool":
            click.echo(escape_terminal_text(f"  │  Tool: {config.tool_name}"))

        if verbose:
            click.echo(f"  │  Max Concurrent Runs: {config.max_concurrent_runs}")
            retry = config.retry_options or RetryOptions()
            retry_label = "LLM Call Retry" if agent_type == "llm" else "Retry"
            retry_info = (
                f"  │  {retry_label}: {retry.attempts} attempts, "
                f"{retry.initial_delay:g}-{retry.max_delay:g}s backoff"
            )
            if agent_type != "llm" and retry.rerun_middleware:
                retry_info += " (rerun middleware)"
            click.echo(retry_info)
            if agent_type == "llm":
                click.echo(f"  │  LLM Attempt Timeout: {retry.attempt_timeout:g}s (capped by remaining run time)")
            if config.timeout:
                click.echo(f"  │  Timeout: {config.timeout}s")

        if agent_type == "llm":
            if agent.tools:
                tool_names = [t.ref or t.name for t in agent.tools]
                click.echo(escape_terminal_text(f"  │  Tools: {', '.join(tool_names)}"))
            else:
                click.echo("  │  Tools: (none)")

            if config.mcp_servers:
                for mcp_server in config.mcp_servers:
                    bridge_suffix = f" via bridge {mcp_server.bridge}" if mcp_server.bridge else ""
                    condition_suffix = f" [if: {mcp_server.condition}]" if mcp_server.condition else ""
                    optional_suffix = " (optional)" if mcp_server.optional else ""
                    credential_suffix = (
                        f" [credential: {mcp_server.credential.name} for {mcp_server.credential.user}]"
                        if mcp_server.credential else ""
                    )
                    click.echo(escape_terminal_text(
                        f"  │  MCP Server: {mcp_server.name} ({mcp_server.url})"
                        f"{bridge_suffix}{condition_suffix}{optional_suffix}{credential_suffix}"
                    ))

        if agent_type in ("workflow", "sequential"):
            for ref in config.agents:
                if ref not in loaded_agent_names:
                    click.echo(escape_terminal_text(f"  │  ✗ Unknown agent: '{ref}'"))

        click.echo("  └─")
        click.echo()

    if api_spec_warnings:
        _step(f"{len(api_spec_warnings)} API spec tool ref(s) skipped (validated at deploy time):")
        for ref in api_spec_warnings:
            _info(f"- {ref}")

    if connector_tool_warnings:
        _step(f"{len(connector_tool_warnings)} connector tool ref(s) not checked locally:")
        for warning in connector_tool_warnings:
            _info(f"- {warning}")

    if errors:
        _step(f"Validation failed with {len(errors)} error(s):")
        for err in errors:
            _err(err)
        return False

    _done("Project validation complete. To deploy, push to your repository or run `connic deploy`.")
    return True


register_migrate_command(main, _write_essential_files, _run_lint)

@main.command()
@click.option("--verbose", "-v", is_flag=True, help="Show detailed output")
@click.option("--fix", is_flag=True, help="Rewrite deprecated settings in agents/ and connectors/ to their replacements")
def lint(verbose: bool, fix: bool):
    """Validate agent configurations and tools.

    Loads all agents and tools, validates configurations,
    and displays a summary of the project.
    """
    _h1("Lint")
    if fix:
        from .lint_fix import fix_deprecations

        _step("Fixing deprecated settings...")
        try:
            report = fix_deprecations()
        except ValueError as e:
            _fail_and_exit(str(e))
        for path in report.changed:
            _ok(f"Rewrote {path}")
        if not report.changed:
            _info("Nothing to rewrite")
        for note in report.notes:
            _warn(note)
    if not _run_lint(verbose=verbose):
        sys.exit(1)


@main.command()
def tools():
    """List all available tools in the project."""
    _h1("Tools")
    try:
        loader = ProjectLoader(".", validation_only=True)
        discovered = loader.discover_tools()
    except FileNotFoundError:
        _fail_and_exit("No tools/ directory found.")

    if discovered:
        _step("Available tools:")
        for module, functions in sorted(discovered.items()):
            _info(f"{module.replace('.', '/')}.py:")
            for func_name in functions:
                try:
                    tool = loader._resolve_tools(f"{module}.{func_name}")[0]
                    desc = tool.description.split('\n')[0][:60]
                    if len(tool.description.split('\n')[0]) > 60:
                        desc += "..."
                    _info(f"  - {func_name}: {desc}")
                except Exception:
                    _info(f"  - {func_name}")

        _step("Reference in agent YAML:")
        _info("Use the exact module path under tools/, e.g. <module>.<function> or <directory>.<module>.<function>")
    else:
        _step("No tools found in tools/ directory.")
        _info("Create Python files in tools/ with typed functions.")

    connectors, _ = loader._read_connector_files()
    connector_tools = {
        key: sorted(TOOL_OPERATIONS.get(connector.type, ()))
        for key, connector in connectors.items()
    }
    if any(connector_tools.values()):
        _step("Connector tools:")
        for key, operations in connector_tools.items():
            if operations:
                _info(f"connectors/{key}.yaml ({connectors[key].type}): {', '.join(operations)}")
        _info("Reference them as connector:<key>.<tool>, or connector:<key>.* for all tools of a connector")


# =============================================================================
# Test Command - Cloud Dev Mode with Hot Reload
# =============================================================================


# Backend `phase` strings → one-line user-facing labels. Unknown phases are
# shown verbatim so the CLI is forward-compatible with new backend additions.
_TEST_PHASE_LABELS = {
    "validating": "Validating uploaded files on backend...",
    "building": "Building tests...",
    "starting_container": "Starting test runner container...",
    "running_tests": "Test runner is executing your test cases...",
    "done": "Test runner finished.",
    "error": "Backend reported an error.",
}


def _test_api_error_exit_code(status_code: int) -> int:
    return 1 if 400 <= status_code < 500 and status_code not in (408, 429) else 2


class _TestRunSubmissionError(RuntimeError):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.exit_code = _test_api_error_exit_code(status_code)


def _is_test_suite(path: Path) -> bool:
    return path.suffix.lower() == ".yaml" and path.parts[0] == "tests" and not _is_under(path, TEST_FILES_PREFIX)


def _package_project_for_tests(*, quiet: bool = False) -> tuple[bytes, list[Path], int]:
    """Validate project files and build the gzip tarball used by `/test-runs`.

    Returns ``(tar_data, valid_files, n_test_files)``. Raises ``ValueError``
    on validation or size errors. Whether ``n_test_files == 0`` is fatal is
    up to the caller.
    """
    if not quiet:
        _step("Validating project files...")
    tar_data, valid_files = _package_project_files(include_apps=True, app_sources=False)
    test_files = [f for f in valid_files if _is_test_suite(f)]
    if not quiet:
        _ok(f"{len(valid_files)} files, {len(test_files)} test file(s)")
        _step("Packaging upload...")
    if not quiet:
        _ok(f"{len(tar_data):,} bytes")
    return tar_data, valid_files, len(test_files)


def _kickoff_test_run(
    client: "httpx.Client",
    project_id: str,
    env_id: str,
    tar_data: bytes,
    test_filter: str | None = None,
) -> str:
    """POST a tarball as a test run. Returns the new ``test_run_id``.

    Raises ``RuntimeError`` with a user-facing message on any non-2xx response.
    """
    import base64

    body: dict = {
        "files_data": base64.b64encode(tar_data).decode("utf-8"),
        "environment_id": env_id,
    }
    if test_filter:
        body["test_filter"] = test_filter
    resp = client.post(
        f"/projects/{project_id}/test-runs",
        json=body,
    )
    if resp.status_code == 400:
        raise _TestRunSubmissionError(f"Test request rejected: {_response_error_text(resp)}", resp.status_code)
    if resp.status_code not in (200, 202):
        raise _TestRunSubmissionError(f"Failed to start test run: {_response_error_text(resp)}", resp.status_code)
    return resp.json()["id"]


def _poll_test_run(client: "httpx.Client", poll_url: str, *, quiet: bool = False) -> dict:
    """Poll a test run until it reaches a terminal status. Returns the result dict.

    Prints phase transitions and the "running N cases" announcement unless
    ``quiet``. Tolerates a handful of consecutive transient network errors
    before giving up (raises ``RuntimeError``).
    """
    import time

    last_phase: str | None = None
    announced_running = False
    consecutive_poll_errors = 0
    while True:
        try:
            resp = client.get(poll_url)
        except httpx.RequestError as e:
            consecutive_poll_errors += 1
            if consecutive_poll_errors >= 5:
                raise RuntimeError(f"Lost contact with backend ({e!s})")
            time.sleep(5)
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to poll test run: {resp.text}")
        consecutive_poll_errors = 0
        result = resp.json()
        phase = result.get("phase")
        if not quiet:
            if phase and phase != last_phase:
                _step(_TEST_PHASE_LABELS.get(phase, phase))
                last_phase = phase
            if not announced_running and phase == "running_tests" and result.get("total_cases"):
                _info(f"Running {result['total_cases']} test case(s)...")
                announced_running = True
        if result["status"] in ("passed", "failed", "error", "cancelled"):
            return result
        time.sleep(5)


def _render_test_cases(cases: list[dict]) -> None:
    """Render the per-case result table and the failure-detail block (if any)."""
    if not cases:
        return
    click.echo()
    rows = []
    for c in cases:
        cell = (
            click.style(" PASS ", fg="green", bold=True)
            if c["passed"]
            else click.style(" FAIL ", fg="red", bold=True)
        )
        rows.append([
            cell,
            escape_terminal_text(f"{c['agent_name']}::{c['test_name']}"),
            escape_terminal_text(f"{c['successes']}/{c['runs']}"),
            escape_terminal_text(f"{c['success_threshold']}%"),
        ])
    _table(["Result", "Test", "Runs", "Threshold"], rows)

    failed = [c for c in cases if not c["passed"] and c.get("failure_reason")]
    if failed:
        click.echo()
        _step("Failure details:")
        for c in failed:
            _err(f"{c['agent_name']}::{c['test_name']}: {c['failure_reason']}")
            _render_failed_runs(c.get("failed_runs"))


def _render_failed_runs(detail: dict | None) -> None:
    """Render the failed-run drilldown (input/output/context/error/trace) for a case."""
    if not detail or not detail.get("shown"):
        return
    for run in detail["shown"]:
        if run.get("fetch_error"):
            _info(f"  Run {run['run_id']} (could not load: {run['fetch_error']})")
            continue
        _info(f"  Run {run['run_id']}")
        if run.get("input"):
            _info(f"    Input:   {_truncate(run['input'])}")
        if run.get("output"):
            _info(f"    Output:  {_truncate(run['output'])}")
        ctx = run.get("run_context")
        if ctx:
            import json
            _info(f"    Context: {_truncate(json.dumps(ctx))}")
        if run.get("error"):
            _info(f"    Error:   {_truncate(run['error'])}")
        if run.get("traces"):
            _info("    Trace:")
            _render_trace_tree(run["traces"], indent=10)
    remaining = detail.get("total_failed", 0) - len(detail["shown"])
    if remaining > 0:
        _info(f"  … and {remaining} more failed run(s) not shown")


def _discover_test_suites(project_root: Path) -> list[tuple[str, str, "TestFile | None", str | None]]:
    """Parse every uploaded ``tests/**/*.yaml`` suite like the test container does.

    Returns ``(path, agent_name, parsed, error)`` per suite. Raises
    ``ValueError`` when ``tests/`` itself is a symlink.
    """
    import yaml as _yaml

    from .test_schema import SuiteLoader, TestFile

    tests_dir = project_root / "tests"
    if tests_dir.is_symlink():
        raise ValueError(f"Symbolic links are not allowed: {tests_dir}")
    suites: list[tuple[str, str, TestFile | None, str | None]] = []
    if not tests_dir.is_dir():
        return suites
    for path in sorted(tests_dir.rglob("*")):
        rel = path.relative_to(project_root)
        if excluded_project_path(rel) or not _is_test_suite(rel) or not path.is_file():
            continue
        agent_name = path.stem
        try:
            with open(contained_source(path, tests_dir)) as f:
                doc = _yaml.load(f, Loader=SuiteLoader)
            if doc is None:
                continue
            if isinstance(doc, dict) and isinstance(doc.get("agent"), str):
                agent_name = doc["agent"]
            parsed = TestFile.model_validate(doc)
            error = None
        except Exception as e:
            parsed = None
            error = f"{rel}: {e}"
        suites.append((rel.as_posix(), agent_name, parsed, error))
    return suites


def _test_suite_errors(project_root: Path, agent_names: set[str]) -> tuple[int, list[str]]:
    """Check every test suite parses and targets a loaded agent. Returns ``(suite_count, errors)``."""
    import difflib

    try:
        suites = _discover_test_suites(project_root)
    except ValueError as e:
        return 0, [str(e)]
    errors: list[str] = []
    seen_cases: set[tuple[str, str]] = set()
    for path, agent_name, parsed, error in suites:
        if error is not None:
            errors.append(error)
            continue
        for case in parsed.tests:
            identity = (agent_name, case.name)
            if identity in seen_cases:
                errors.append(f"{path}: duplicate test case '{agent_name}/{case.name}'")
            seen_cases.add(identity)
            assets = [Path(TEST_FILES_PREFIX) / name for name in case.files]
            if case.builder:
                assets.append(Path(TEST_BUILDERS_PREFIX) / f"{case.builder}.py")
            mocks = case.mocks if case.mocks is not None else parsed.defaults.mocks
            if mocks:
                assets.append(Path("tests/mocks") / f"{mocks}.py")
            for asset in assets:
                if excluded_project_path(asset) or not (project_root / asset).is_file():
                    errors.append(f"{path}: test '{case.name}' needs {asset.as_posix()} in the upload")
            if case.app is not None and not (project_root / "apps" / f"{case.app}.yaml").is_file():
                errors.append(f"{path}: test '{case.name}' runs as a visitor of unknown app '{case.app}'")
        if agent_name in agent_names:
            continue
        message = f"{path}: unknown agent '{agent_name}'"
        if parsed.agent is None:
            message += " (from the file name; set `agent:` to target another agent)"
        matches = difflib.get_close_matches(agent_name, sorted(agent_names), n=3)
        if matches:
            message += f". Did you mean {', '.join(repr(m) for m in matches)}?"
        errors.append(message)
    return len(suites), errors


def _check_project_suites() -> tuple[int, list[str]]:
    loader = ProjectLoader(".", validation_only=True)
    agents = loader.load_agents() if loader.agents_dir.is_dir() else []
    return _test_suite_errors(Path("."), {agent.config.name for agent in agents})


def _compute_local_coverage(project_root: Path) -> dict:
    """Static, offline test-coverage report.

    Each agent contributes equally to the overall percentage. Per agent:
      - covered / total tools, where a tool counts as covered if it appears
        at least once across that agent's `expected_tool_calls`.
      - Agents with no tools (e.g. workflows): 100% if a test file exists, else 0%.
      - Agents with no test file: 0%.

    Auto-injected discovery markers (`search_tools`, `use_tool`) are excluded
    so users don't get penalised for plumbing they didn't author.
    """
    from .core import AgentType
    from .test_schema import TestFile

    loader = ProjectLoader(str(project_root), validation_only=True)
    try:
        agents = loader.load_agents()
    except FileNotFoundError as e:
        return {"agents": [], "overall": 0.0, "error": str(e)}
    load_error = "; ".join(loader._load_errors) or None

    try:
        discovered = _discover_test_suites(project_root)
    except ValueError as e:
        return {"agents": [], "overall": 0.0, "error": str(e)}
    DISCOVERY_MARKERS = {"search_tools", "use_tool"}

    test_suites: dict[str, list[tuple[TestFile | None, str | None]]] = {}
    for _, agent_name, parsed, error in discovered:
        test_suites.setdefault(agent_name, []).append((parsed, error))

    rows: list[dict] = []
    for agent in agents:
        if getattr(agent.config, "is_test_variant", False):
            continue

        agent_name = agent.config.name
        agent_tools: set[str] = set()
        refs_by_name: dict[str, str] = {}
        for tool in list(agent.tools) + list(agent.discoverable_tools):
            if tool.is_predefined and tool.name in DISCOVERY_MARKERS:
                continue
            agent_tools.add(tool.ref or tool.name)
            refs_by_name[tool.name] = tool.ref or tool.name

        suites = test_suites.get(agent_name, [])
        covered: set[str] = set()
        parse_errors = [error for _, error in suites if error is not None]
        parse_error = "; ".join(parse_errors) if parse_errors else None
        for parsed, error in suites:
            if error is not None or parsed is None:
                continue
            # Tool-agents ARE their body tool: any test run invokes it,
            # so the agent's tool is covered whenever the file has tests.
            if agent.config.type == AgentType.TOOL and parsed.tests:
                covered |= agent_tools
            for case in parsed.tests:
                expected_refs = [
                    entry if isinstance(entry, str) else next(iter(entry.keys()))
                    for entry in case.expected_tool_calls
                ]
                expected_refs.extend(case.expected_tool_call_order)
                for ref in expected_refs:
                    # Connector tools can be expected by the name the model sees: <key>__<tool>.
                    ref = refs_by_name.get(ref, ref)
                    if ref in agent_tools:
                        covered.add(ref)

        if parse_error is not None:
            pct = None
        elif agent_tools:
            pct = 100.0 * len(covered) / len(agent_tools)
        else:
            pct = 100.0 if suites else 0.0

        rows.append({
            "name": agent_name,
            "type": agent.config.type.value if isinstance(agent.config.type, AgentType) else str(agent.config.type),
            "has_tests": bool(suites),
            "tools_total": len(agent_tools),
            "tools_covered": len(covered),
            "uncovered_tools": sorted(agent_tools - covered),
            "percent": pct,
            "parse_error": parse_error,
        })

    valid_rows = [r for r in rows if r.get("parse_error") is None]
    overall = sum(r["percent"] for r in valid_rows) / len(valid_rows) if valid_rows else 0.0
    report = {"agents": rows, "overall": overall}

    reported_names = {row["name"] for row in rows}
    unmatched_errors = [
        error
        for agent_name, suites in test_suites.items()
        if agent_name not in reported_names
        for _, error in suites
        if error is not None
    ]
    report_errors = [load_error] if load_error else []
    if unmatched_errors:
        all_parse_errors = [error for suites in test_suites.values() for _, error in suites if error is not None]
        report_errors.append(f"Test files failed to parse: {'; '.join(all_parse_errors)}")
    if report_errors:
        report["error"] = "; ".join(report_errors)
    return report


def _coverage_color(pct: float) -> str:
    if pct >= 80.0:
        return "green"
    if pct >= 40.0:
        return "yellow"
    return "red"


def _render_coverage(report: dict) -> None:
    """Pretty-print the local coverage report."""
    rows = report["agents"]
    if not rows:
        _warn("No agents found.")
        return

    parse_errors = [r for r in rows if r.get("parse_error")]
    if parse_errors:
        details = "; ".join(f"{r['name']}: {r['parse_error']}" for r in parse_errors)
        _fail_and_exit(f"Test files failed to parse: {details}")

    table_rows: list[list[str]] = []
    for r in rows:
        if not r["has_tests"]:
            tools_cell = click.style("no tests", fg="red")
        elif r["tools_total"] == 0:
            tools_cell = "—"
        else:
            tools_cell = f"{r['tools_covered']}/{r['tools_total']}"
        pct_cell = click.style(f"{r['percent']:5.1f}%", fg=_coverage_color(r["percent"]), bold=True)
        table_rows.append([escape_terminal_text(r["name"]), escape_terminal_text(r["type"]), tools_cell, pct_cell])

    _table(["Agent", "Type", "Tools covered", "Coverage"], table_rows)

    gaps = [r for r in rows if r["has_tests"] and r["uncovered_tools"]]
    if gaps:
        click.echo()
        _step("Uncovered tools:")
        for r in gaps:
            _info(f"{r['name']}: {', '.join(r['uncovered_tools'])}")

    click.echo()
    overall = report["overall"]
    click.secho(
        f"  Overall coverage: {overall:.1f}%  ({len(rows)} agent{'s' if len(rows) != 1 else ''})",
        fg=_coverage_color(overall),
        bold=True,
    )
    click.echo()


def _render_dashboard_link(project_id: str, deployment_id: str, env_id: str) -> None:
    """Print the dashboard link to the deployment that backed a test run."""
    click.echo()
    _step("View detailed results in the dashboard:")
    _info(f"{DEFAULT_BASE_URL}/projects/{project_id}/deployments/{deployment_id}?env={env_id}")


def _run_tests_in_dev_session(client: "httpx.Client", project_id: str, env_id: str) -> None:
    """Run ./tests against the dev session's env. Never calls sys.exit."""
    click.echo()
    suite_count, errors = _check_project_suites()
    if errors:
        for error in errors:
            _err(error)
        return
    if not suite_count:
        _warn("No test suites found in tests/.")
        return
    try:
        tar_data, _, n_tests = _package_project_for_tests()
    except ValueError as e:
        _err(str(e))
        return
    if n_tests == 0:
        _warn("No tests/ directory found — nothing to run.")
        return

    _step("Submitting tests to backend (target: dev session env)...")
    try:
        test_run_id = _kickoff_test_run(client, project_id, env_id, tar_data)
    except (RuntimeError, httpx.RequestError) as e:
        _err(str(e))
        return
    _ok(f"Test run id: {test_run_id}")

    try:
        result = _poll_test_run(client, f"/projects/{project_id}/test-runs/{test_run_id}")
    except RuntimeError as e:
        _err(f"{e}; giving up on this run.")
        return

    if result["status"] == "error":
        _err(f"Test run errored: {result.get('error') or 'unknown error'}")
        return

    if result["status"] == "cancelled":
        _warn("Test run was cancelled.")
        return

    cases = result.get("cases", [])
    _render_test_cases(cases)
    if result.get("deployment_id"):
        _render_dashboard_link(project_id, result["deployment_id"], env_id)

    click.echo()
    passed_n = sum(1 for c in cases if c["passed"])
    summary = f"{passed_n}/{len(cases)} cases passed."
    if result["status"] == "passed":
        click.secho(f"  ✓ {summary}", fg="green", bold=True)
    else:
        click.secho(f"  ✗ {summary}", fg="red", bold=True)
    click.echo()


def _load_project_config() -> dict:
    try:
        config = json.loads(Path(".connic").read_text())
        return config if isinstance(config, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_dev_preference(project_id: str, name: str) -> None:
    connic_file = Path(".connic")
    try:
        config = json.loads(connic_file.read_text()) if connic_file.exists() else {}
        if not isinstance(config, dict):
            raise ValueError("expected a JSON object")
        config["preferred_dev_environment"] = {"project_id": project_id, "name": name}
        connic_file.write_text(json.dumps(config, indent=2) + "\n")
    except (OSError, ValueError) as exc:
        _warn(f"Could not save the preferred dev environment to .connic: {exc}")


def _choose_dev_environment(client: "httpx.Client", project_id: str, config: dict) -> str | None:
    preference = config.get("preferred_dev_environment")
    preferred_name = None
    if isinstance(preference, dict) and preference.get("project_id") == project_id:
        preferred_name = preference.get("name")
    if preferred_name:
        resp = client.get(f"/projects/{project_id}/environments")
        if resp.status_code not in (200, 403):
            _fail_and_exit(f"Failed to get environments: {_response_error_text(resp)}")
        if resp.status_code == 200 and not any(
            env["name"] == preferred_name
            and env.get("env_type") == "test"
            and not env.get("is_ephemeral")
            and env.get("can_use_dev_session", True)
            for env in resp.json()
        ):
            _warn(f"Preferred environment '{preferred_name}' is no longer available.")
            preferred_name = None

    _step("Choose a dev environment:")
    choices = []
    if preferred_name:
        choices.append((f"Reuse {preferred_name} (preferred)", preferred_name))
    choices.extend([
        ("Reusable test environment (kept for later)", ""),
        ("Quick test (deleted when the session ends)", None),
    ])
    selected = _select_option("Dev environment", [label for label, _ in choices])
    name = choices[selected][1]
    if name == "":
        while not name:
            name = click.prompt("  Environment name").strip()
            if not name:
                _err("Enter a name for the reusable environment.")
    return name


def _missing_build_tool(command: str) -> str | None:
    """The first of node and the build command's program that isn't on PATH, if any."""
    words = [word for word in command.split() if not re.match(r"[A-Za-z_]\w*=", word)]
    return next((tool for tool in ("node", *words[:1]) if shutil.which(tool) is None), None)


def _app_watch_path(relative: tuple[str, ...], output: str) -> bool:
    """Whether apps/<relative> is app source a local build reads, not dependencies, hidden files or build output."""
    inside = relative[1:]
    output_parts = PurePosixPath(output).parts
    return is_app_source(relative) and not (
        inside and (inside[0] in APP_BUILD_FOLDERS or inside[:len(output_parts)] == output_parts)
    )


def _app_source_fingerprint(key: str, output: str) -> str:
    """Hash of an app's sources. Builds can touch their own files, so rebuilds only run when contents changed."""
    apps_dir = Path(APPS_DIRECTORY)
    digest = hashlib.sha256()
    for root, dirnames, filenames in os.walk(apps_dir / key):
        base = Path(root)
        relative = base.relative_to(apps_dir).parts
        dirnames[:] = sorted(name for name in dirnames if _app_watch_path((*relative, name), output))
        for name in sorted(filenames):
            path = base / name
            if (
                not _app_watch_path((*relative, name), output)
                or path.suffix.lower() not in APP_TEXT_EXTENSIONS | APP_BINARY_EXTENSIONS
            ):
                continue
            try:
                content = path.read_bytes()
            except OSError:
                continue
            digest.update(f"{path.as_posix()}\0".encode() + hashlib.sha256(content).digest())
    return digest.hexdigest()


def _build_app(key: str, build: AppBuild) -> bytes:
    """Run an app's build command in apps/<key>/ and pack its output folder as a gzip tar.

    Raises ValueError with the command's output when the build fails.
    """
    import io
    import tarfile

    app_dir = Path(APPS_DIRECTORY) / key
    if not app_dir.is_dir():
        raise ValueError(f"{app_dir}/ doesn't exist")
    result = subprocess.run(
        build.command, shell=True, cwd=app_dir, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
    )
    if result.returncode != 0:
        raise ValueError(f"`{build.command}` exited with code {result.returncode}\n{result.stdout.strip()}")
    output = project_destination(app_dir / build.output, app_dir)
    if not output.is_dir():
        raise ValueError(f"The build didn't create {output}/")

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for root, dirnames, filenames in os.walk(output):
            base = Path(root)
            dirnames.sort()
            for name in [*dirnames, *filenames]:
                if (base / name).is_symlink():
                    raise ValueError(f"Symbolic links are not allowed: {base / name}")
            for name in sorted(filenames):
                tar.add(base / name, arcname=(base / name).relative_to(output).as_posix())
    return buffer.getvalue()


def _upload_app_build(client: "httpx.Client", session_id: str, key: str, content: bytes) -> str:
    """Upload a local app build to the dev session and return the app's URL."""
    resp = client.post(
        f"/test-sessions/{session_id}/apps/{key}",
        files={"file": (f"{key}.tar.gz", content, "application/gzip")},
        timeout=120.0,
    )
    if resp.status_code != 200:
        raise ValueError(f"Upload failed: {_response_error_text(resp)}")
    return resp.json()["url"]


@main.command()
@click.argument("name", required=False, default=None)
@click.option("--quick", is_flag=True, help="Start an ephemeral test without prompting; deleted on exit.")
@click.option("--api-url", envvar="CONNIC_API_URL", default=DEFAULT_API_URL, help="connic API URL")
@click.option("--api-key", envvar="CONNIC_API_KEY", default=None, help="connic API key")
@click.option("--project-id", envvar="CONNIC_PROJECT_ID", default=None, help="connic project ID")
def dev(name: str | None, quick: bool, api_url: str, api_key: str, project_id: str):
    """
    Start a dev session with hot-reload against connic cloud.

    Creates an isolated test environment and syncs your local source files
    for rapid development. Source changes are reflected in 2-5 seconds;
    requirements.txt changes require recreating the session. Connectors and
    apps are applied to the test environment like a deploy; apps are built
    locally and rebuilt when their sources change.

    \b
    Examples:
        connic dev               # Choose a reusable environment or a quick test
        connic dev --quick       # Ephemeral test env (auto-deleted on exit)
        connic dev my-feature    # Named test env (persists after exit)

    Environment variables:
        CONNIC_API_URL      - API URL (default: https://api.connic.co/v1)
        CONNIC_API_KEY      - Your API key
        CONNIC_PROJECT_ID   - Your project ID
    """
    import hashlib
    import queue
    import signal
    import threading
    import time

    import httpx
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    # Raw-mode keypress reading is Unix-only; on Windows we fall back to Ctrl+C.
    try:
        import select as _select_mod
        import termios as _termios_mod
        import tty as _tty_mod
        _KEYS_SUPPORTED = True
    except ImportError:
        _select_mod = None
        _termios_mod = None
        _tty_mod = None
        _KEYS_SUPPORTED = False
    
    if quick and name is not None:
        raise click.UsageError("Use either --quick or an environment name, not both.")
    if name is not None:
        name = name.strip()
        if not name:
            raise click.UsageError("The environment name cannot be empty.")
    config = _load_project_config()
    api_key = api_key or config.get("api_key")
    project_id = project_id or config.get("project_id")
    
    _h1("Dev")

    if not api_key:
        _err("API key required. Set CONNIC_API_KEY or use --api-key")
        _info("Create one in the dashboard: Project Settings → API Keys & MCP Auth → Create Key")
        _info("Or run: connic login")
        sys.exit(1)

    if not project_id:
        _err("Project ID required. Set CONNIC_PROJECT_ID or use --project-id")
        _info("Find your Project ID in the dashboard: Project Settings → General")
        _info("Or run: connic login")
        sys.exit(1)

    # Validate local project
    _step("Validating project files...")
    try:
        loader = ProjectLoader(".", validation_only=True)
        agents = loader.load_agents()
        if loader._load_errors:
            _step(f"Validation failed with {len(loader._load_errors)} error(s):")
            for error in loader._load_errors:
                _err(error)
            sys.exit(1)
        if not agents:
            _fail_and_exit("No agents found. Run `connic init` first.")
        apps = loader.load_apps(loader.load_connectors(agents), agents=agents)
        if loader._load_errors:
            _step(f"Validation failed with {len(loader._load_errors)} error(s):")
            for error in loader._load_errors:
                _err(error)
            sys.exit(1)
        agent_summaries = [
            f"{a.config.name} ({a.config.source_path})" if a.config.source_path else a.config.name
            for a in agents
        ]
        _ok(f"{len(agents)} agent(s): {', '.join(agent_summaries)}")
        if apps:
            _ok(f"{len(apps)} app(s): {', '.join(apps)}")
    except Exception as e:
        _fail_and_exit(f"Error loading project: {e}")

    headers = {
        "Authorization": f"Bearer {api_key}",
    }
    client = httpx.Client(base_url=api_url, headers=headers, timeout=120.0)
    
    session_id = None
    cleaned_up = False
    server_terminated = False  # True if session was already cleaned up by server
    watch_cleanup = None
    
    def cleanup():
        """Clean up dev session on exit."""
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True

        # Skip cleanup if server already terminated the session
        if session_id and not server_terminated:
            click.echo()
            _step("Cleaning up dev session...")
            try:
                resp = client.delete(f"/test-sessions/{session_id}")
                if resp.status_code == 200:
                    result = resp.json()
                    if result.get("environment_deleted"):
                        _ok("Ephemeral environment deleted.")
                    else:
                        _ok("Session ended (named environment preserved).")
                elif resp.status_code != 404:
                    _warn(f"Cleanup returned {resp.status_code}")
            except Exception as e:
                _warn(f"Cleanup failed: {e}")
        client.close()
    
    # Register cleanup handler
    def signal_handler(sig, frame):
        sys.exit(0)

    try:
        if name is None and not quick:
            name = _choose_dev_environment(client, project_id, config)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        # Create test session
        _step("Creating dev session...")
        body = {}
        if name:
            body["name"] = name
            _info(f"Using named environment: {name}")
        else:
            _info("Creating ephemeral environment (will be deleted on exit)")

        resp = client.post(f"/projects/{project_id}/test-sessions", json=body)

        if resp.status_code == 409:
            try:
                detail = resp.json().get("detail", "")
            except Exception:
                detail = resp.text
            _err(detail)
            _info("To stop an existing session, press Ctrl+C in the terminal where it's running.")
            sys.exit(1)
        elif resp.status_code != 200:
            _fail_and_exit(f"Error creating dev session: {resp.text}")

        session_data = resp.json()
        session_id = session_data["id"]
        env_id = session_data["environment_id"]
        env_name = session_data["environment_name"]
        if name:
            _save_dev_preference(project_id, env_name)

        _ok(f"Session id: {session_id}")
        _ok(f"Environment: {env_name}")

        # Poll for container to be ready
        _step("Starting dev runner container (this can take a minute on first build)...")
        max_wait = 600  # 10 minutes max
        poll_interval = 3
        waited = 0
        container_ready = False

        consecutive_errors = 0
        while waited < max_wait:
            try:
                status_resp = client.get(f"/test-sessions/{session_id}")
                if status_resp.status_code == 200:
                    consecutive_errors = 0
                    status_data = status_resp.json()
                    container_status = status_data.get("container_status", "starting")

                    if container_status == "running":
                        _ok("Container: running")
                        container_ready = True
                        break
                    elif container_status == "failed":
                        _err("Container failed to start")
                        cleanup()
                        sys.exit(1)
                else:
                    consecutive_errors += 1

            except Exception:
                consecutive_errors += 1

            time.sleep(poll_interval)
            waited += poll_interval

        if not container_ready:
            _err("Container did not start within 10 minutes")
            _info("Check backend logs for details")
            cleanup()
            sys.exit(1)
        
        # Create and upload tarball of agent files
        def create_tarball() -> tuple[bytes, str]:
            """Create a tarball of agent files and return (content, hash)."""
            content, _ = _package_project_files(include_apps=True, app_sources=False)
            content_hash = hashlib.sha256(content).hexdigest()
            return content, content_hash
        
        def upload_files() -> _DevUploadResult:
            """Upload current files to the test session."""
            try:
                content, content_hash = create_tarball()
            except ValueError as e:
                return _DevUploadResult("failed", error=str(e))
            
            upload_resp = client.post(
                f"/test-sessions/{session_id}/files",
                files={"file": ("files.tar.gz", content, "application/gzip")},
                timeout=60.0,
            )
            
            if upload_resp.status_code == 200:
                result = upload_resp.json()
                return _DevUploadResult(
                    "ok",
                    files_hash=result.get("files_hash"),
                    size_bytes=result.get("size_bytes") or 0,
                    warnings=tuple(result.get("warnings") or ()),
                )
            detail = _response_error_text(upload_resp)
            if upload_resp.status_code == 409 and detail.startswith("requirements.txt changed."):
                return _DevUploadResult("recreate_session", error=detail)
            if upload_resp.status_code == 409:
                return _DevUploadResult("failed", error=f"Upload failed: {detail}")
            if upload_resp.status_code == 400 and "not active" in detail.lower():
                return _DevUploadResult("session_ended")
            if upload_resp.status_code == 400:
                return _DevUploadResult("failed", error=f"Upload failed: {detail}")
            if upload_resp.status_code == 404:
                return _DevUploadResult("session_ended")
            return _DevUploadResult("failed", error=f"Upload failed: {detail}")

        def report_runner_load(files_hash: str) -> bool:
            """Print whether the runner loaded ``files_hash``; False while it hasn't finished loading it."""
            try:
                status_resp = client.get(f"/test-sessions/{session_id}/status")
            except httpx.RequestError:
                return False
            if status_resp.status_code != 200 or status_resp.json().get("runner_files_hash") != files_hash:
                return False
            error = status_resp.json().get("runner_error")
            stamp = time.strftime('%H:%M:%S')
            if error:
                click.secho(f"  [{stamp}]     ! The runner could not load these files:", fg="yellow", err=True)
                for line in error.splitlines():
                    click.echo(f"  [{stamp}]       {escape_terminal_text(line)}", err=True)
                click.echo(f"  [{stamp}]     Fix the issue and save to retry...")
            else:
                click.secho(f"  [{stamp}]     ✓ Runner loaded the changes", fg="green")
            return True

        # Initial upload
        _step("Uploading initial files...")
        current_hash = None
        uploaded = upload_files()
        if uploaded.status == "session_ended":
            _err("Session ended unexpectedly")
            cleanup()
            sys.exit(1)
        elif uploaded.status == "recreate_session":
            _warn(uploaded.error)
            current_hash = None  # Will retry on file change
        elif uploaded.status == "failed":
            _warn(uploaded.error)
            _info("Fix the issue and save to retry...")
            current_hash = None  # Will retry on file change
        elif uploaded.files_hash:
            current_hash = uploaded.files_hash
            _ok(f"Uploaded {uploaded.size_bytes} bytes (hash: {current_hash[:16]}...)")
        for warning in uploaded.warnings:
            _warn(warning)
        # The runner reports each upload it loads; watch until it has, then show the outcome.
        awaiting_runner_hash = current_hash
        awaiting_runner_since = time.time()

        app_urls: dict[str, str] = {}
        app_fingerprints: dict[str, str] = {}
        pending_apps: set[str] = set()
        build_tool_errors: set[str] = set()

        def report_app_failure(key: str, error: str) -> None:
            message, _, output = error.partition("\n")
            _err(f"{key}: {message}")
            for line in output.splitlines():
                _info(line)
            if key in app_urls:
                _info(f"The last good build stays live at {app_urls[key]}")

        def build_apps(keys: set[str], *, stamped: bool) -> None:
            """Build apps locally and upload their output. A failed build keeps the last uploaded one."""
            for key in sorted(keys):
                app = apps.get(key)
                if app is None or app.build is None:
                    continue
                if app.for_environment(env_name, dev=True) is None:
                    _warn(f"{key}: apps/{key}.yaml doesn't list {env_name} in environments; add dev to serve it in connic dev")
                    continue
                tool = _missing_build_tool(app.build.command)
                if tool is not None:
                    error = (
                        f"Node.js isn't installed or isn't on PATH; install Node.js {app.build.node} to build apps locally"
                        if tool == "node" else f"apps/{key}: {tool} isn't installed or isn't on PATH"
                    )
                    if error not in build_tool_errors:
                        build_tool_errors.add(error)
                        _err(error)
                    continue
                fingerprint = _app_source_fingerprint(key, app.build.output)
                if app_fingerprints.get(key) == fingerprint:
                    continue
                if stamped:
                    click.echo(f"  [{time.strftime('%H:%M:%S')}] → Building app {key}...")
                else:
                    _step(f"Building app {key}...")
                try:
                    content = _build_app(key, app.build)
                except ValueError as e:
                    # The same sources fail the same way, and a failing build can touch its own files: wait for a change.
                    app_fingerprints[key] = fingerprint
                    report_app_failure(key, str(e))
                    continue
                except OSError as e:
                    report_app_failure(key, f"Could not package the build: {e}")
                    continue
                try:
                    url = _upload_app_build(client, session_id, key, content)
                except ValueError as e:
                    report_app_failure(key, str(e))
                    continue
                except httpx.HTTPError as e:
                    report_app_failure(key, f"Upload failed: {str(e) or type(e).__name__}")
                    continue
                app_fingerprints[key] = fingerprint
                app_urls[key] = url
                _ok(f"{key} → {url}")

        def reload_apps() -> None:
            """Reload apps/*.yaml and queue builds for new apps and changed build settings."""
            nonlocal apps
            app_loader = ProjectLoader(".", validation_only=True)
            app_agents = app_loader.load_agents()
            loaded = app_loader.load_apps(app_loader.load_connectors(app_agents), agents=app_agents)
            if app_loader._load_errors:
                for error in app_loader._load_errors:
                    _err(error)
                return
            for key, app in loaded.items():
                if key not in apps or app.build != apps[key].build or key not in app_fingerprints:
                    app_fingerprints.pop(key, None)
                    pending_apps.add(key)
            apps = loaded

        build_apps(set(apps), stamped=False)

        keys_active = _KEYS_SUPPORTED and sys.stdin.isatty()

        _step("Watching for file changes...")
        dashboard_url = f"{DEFAULT_BASE_URL}/projects/{project_id}/agents?env={env_id}"
        _info(f"View and trigger your agents: {dashboard_url}")

        last_upload_time = time.time()
        pending_upload = False
        apps_changed = False
        next_upload_label: str | None = None
        DEBOUNCE_SECONDS = 1.0  # Wait for changes to settle

        # Keypress reader: daemon thread pushes intents onto a queue drained by the main loop.
        key_queue: "queue.Queue[str]" = queue.Queue()
        key_stop = threading.Event()
        key_old_termios = None
        key_thread = None

        def stop_key_reader():
            key_stop.set()
            try:
                if key_thread is not None:
                    try:
                        key_thread.join(timeout=1.0)
                    except RuntimeError:
                        pass
            finally:
                if key_old_termios is not None and _termios_mod is not None:
                    _termios_mod.tcsetattr(
                        sys.stdin.fileno(),
                        _termios_mod.TCSADRAIN,
                        key_old_termios,
                    )

        watch_cleanup = stop_key_reader

        def _key_reader_loop():
            assert _select_mod is not None
            while not key_stop.is_set():
                try:
                    r, _, _ = _select_mod.select([sys.stdin], [], [], 0.2)
                except (OSError, ValueError):
                    return
                if not r:
                    continue
                try:
                    ch = sys.stdin.read(1)
                except (OSError, ValueError):
                    return
                if not ch:
                    return
                low = ch.lower()
                if low == "r":
                    key_queue.put("refresh")
                elif low == "t":
                    key_queue.put("test")
                elif low == "q":
                    key_queue.put("quit")

        if keys_active:
            try:
                key_old_termios = _termios_mod.tcgetattr(sys.stdin.fileno())
                _tty_mod.setcbreak(sys.stdin.fileno())
                key_thread = threading.Thread(target=_key_reader_loop, daemon=True)
                key_thread.start()
            except (OSError, RuntimeError):
                stop_key_reader()
                keys_active = False
                key_old_termios = None
                key_thread = None

        if keys_active:
            _info("Keys: [r] refresh  [t] run tests  [q] quit  (or Ctrl+C)")
        else:
            _info("Press Ctrl+C to stop.")
        click.echo()

        observer = None

        def stop_watching():
            try:
                if observer is not None:
                    observer.stop()
                    try:
                        observer.join()
                    except RuntimeError:
                        pass
            finally:
                stop_key_reader()

        watch_cleanup = stop_watching

        project_root = Path.cwd()
        directory_watches = {}

        def watch_directory(dirname):
            previous_watch = directory_watches.pop(dirname, None)
            if previous_watch is not None:
                observer.unschedule(previous_watch)
            dirpath = Path(dirname)
            if dirpath.is_dir() and not dirpath.is_symlink():
                try:
                    directory_watches[dirname] = observer.schedule(handler, str(dirpath), recursive=True)
                except (FileNotFoundError, NotADirectoryError):
                    # A later creation event will retry if the directory disappeared.
                    pass

        class FileChangeHandler(FileSystemEventHandler):
            def on_any_event(self, event):
                nonlocal pending_upload, last_upload_time, apps_changed

                if event.event_type not in {"created", "modified", "deleted", "moved"}:
                    return
                if event.is_directory and event.event_type == "modified":
                    return

                changed_paths = []
                app_source_paths = []
                for event_path in (event.src_path, getattr(event, "dest_path", "")):
                    if not event_path:
                        continue
                    try:
                        path = Path(os.path.abspath(event_path)).relative_to(project_root)
                    except ValueError:
                        continue
                    if not path.parts or excluded_project_path(path):
                        continue
                    if path.parts[0] in (*PROJECT_DIRECTORIES, RETRIEVAL_DIRECTORY) or (
                        not event.is_directory and path == Path("requirements.txt")
                    ):
                        changed_paths.append(path)
                    elif path.parts[0] == APPS_DIRECTORY:
                        # apps/<key>.yaml goes into the upload; apps/<key>/ sources trigger a local build.
                        if len(path.parts) == 1 or (len(path.parts) == 2 and path.suffix == ".yaml" and not event.is_directory):
                            changed_paths.append(path)
                            apps_changed = True
                        elif (
                            (app := apps.get(path.parts[1])) is not None
                            and app.build is not None
                            and _app_watch_path(path.parts[1:], app.build.output)
                            and (event.is_directory or path.suffix.lower() in APP_TEXT_EXTENSIONS | APP_BINARY_EXTENSIONS)
                        ):
                            app_source_paths.append(path)
                            pending_apps.add(path.parts[1])

                if not changed_paths and not app_source_paths:
                    return

                if event.is_directory:
                    for path in changed_paths:
                        if len(path.parts) == 1:
                            # Replace stale watches after a directory is moved or recreated.
                            watch_directory(path.name)

                click.echo(f"  [{time.strftime('%H:%M:%S')}] → Detected change: {(changed_paths or app_source_paths)[-1].name}")
                if changed_paths:
                    pending_upload = True
                last_upload_time = time.time()

        observer = Observer()
        handler = FileChangeHandler()

        for dirname in (*PROJECT_DIRECTORIES, RETRIEVAL_DIRECTORY, APPS_DIRECTORY):
            watch_directory(dirname)

        # Watch requirements.txt and supported directories added after startup.
        observer.schedule(handler, ".", recursive=False)

        observer.start()
        
        # Track last status check time
        last_status_check = time.time()
        STATUS_CHECK_INTERVAL = 30  # Check session status every 30 seconds
        last_runner_check = 0.0
        RUNNER_CHECK_INTERVAL = 2
        RUNNER_WATCH_SECONDS = 900  # The first load installs requirements.txt, which may take up to 10 minutes

        try:
            while True:
                time.sleep(0.5)

                if keys_active:
                    try:
                        intent = key_queue.get_nowait()
                    except queue.Empty:
                        intent = None
                    if intent == "quit":
                        click.echo()
                        click.echo(f"  [{time.strftime('%H:%M:%S')}] → Quit requested")
                        break
                    elif intent == "refresh":
                        if not pending_upload:
                            next_upload_label = "Manual refresh — uploading"
                        pending_upload = True
                        app_fingerprints.clear()
                        pending_apps.update(apps)
                        last_upload_time = time.time() - DEBOUNCE_SECONDS
                    elif intent == "test":
                        _run_tests_in_dev_session(client, project_id, env_id)
                        # Drop any keypresses queued while tests were running.
                        while True:
                            try:
                                key_queue.get_nowait()
                            except queue.Empty:
                                break
                        last_status_check = time.time()
                        click.echo(f"  [{time.strftime('%H:%M:%S')}] → Back to watching. Keys: [r] refresh  [t] run tests  [q] quit")

                # Periodically check if session is still active
                if (time.time() - last_status_check) >= STATUS_CHECK_INTERVAL:
                    last_status_check = time.time()
                    try:
                        status_resp = client.get(f"/test-sessions/{session_id}/status")
                        if status_resp.status_code == 404:
                            click.echo()
                            click.secho(f"  [{time.strftime('%H:%M:%S')}] ! Session ended (deleted by server)", fg="yellow")
                            click.echo("    Session was cleaned up due to inactivity or manual deletion.")
                            server_terminated = True
                            break
                        elif status_resp.status_code == 200:
                            status_data = status_resp.json()
                            if status_data.get("status") != "active":
                                click.echo()
                                status = status_data.get('status')
                                click.secho(f"  [{time.strftime('%H:%M:%S')}] ! Session ended (status: {escape_terminal_text(str(status))})", fg="yellow")
                                click.echo("    Session was stopped due to inactivity timeout.")
                                server_terminated = True
                                break
                    except httpx.RequestError:
                        # Network error - don't break, just skip this check
                        pass

                # Check if we need to upload (with debounce)
                if pending_upload and (time.time() - last_upload_time) >= DEBOUNCE_SECONDS:
                    pending_upload = False
                    label = next_upload_label or "Files changed, uploading..."
                    next_upload_label = None
                    click.echo(f"  [{time.strftime('%H:%M:%S')}] → {label}")

                    uploaded = upload_files()
                    if uploaded.status == "session_ended":
                        click.echo()
                        click.secho(f"  [{time.strftime('%H:%M:%S')}] ! Session ended", fg="yellow")
                        click.echo("    Session was stopped due to inactivity timeout.")
                        server_terminated = True
                        break
                    elif uploaded.status in ("recreate_session", "failed"):
                        click.secho(f"  [{time.strftime('%H:%M:%S')}]     ! {escape_terminal_text(uploaded.error)}", fg="yellow", err=True)
                        if uploaded.status == "failed":
                            click.echo(f"  [{time.strftime('%H:%M:%S')}]     Fix the issue and save to retry...")
                    elif uploaded.files_hash and uploaded.files_hash != current_hash:
                        current_hash = uploaded.files_hash
                        click.secho(f"  [{time.strftime('%H:%M:%S')}]     ✓ Uploaded {uploaded.size_bytes} bytes", fg="green")
                        awaiting_runner_hash, awaiting_runner_since = current_hash, time.time()
                    elif uploaded.files_hash == current_hash:
                        click.echo(f"  [{time.strftime('%H:%M:%S')}]     No content changes detected")
                    for warning in uploaded.warnings:
                        click.secho(f"  [{time.strftime('%H:%M:%S')}]     ! {escape_terminal_text(warning)}", fg="yellow", err=True)

                # A runner that scaled to zero loads the files on its next run, so stop watching eventually.
                if awaiting_runner_hash and (time.time() - last_runner_check) >= RUNNER_CHECK_INTERVAL:
                    last_runner_check = time.time()
                    if report_runner_load(awaiting_runner_hash) or time.time() - awaiting_runner_since > RUNNER_WATCH_SECONDS:
                        awaiting_runner_hash = None

                # Build apps after the upload so new apps/<key>.yaml files are applied first.
                if (pending_apps or apps_changed) and (time.time() - last_upload_time) >= DEBOUNCE_SECONDS:
                    if apps_changed:
                        apps_changed = False
                        reload_apps()
                    keys = set(pending_apps)
                    pending_apps.difference_update(keys)
                    build_apps(keys, stamped=True)

        except KeyboardInterrupt:
            pass
    
    except click.Abort:
        raise
    except Exception as e:
        _err(str(e))
        import traceback
        traceback.print_exc()
        raise
    finally:
        try:
            if watch_cleanup is not None:
                watch_cleanup()
        finally:
            cleanup()


@main.command()
@click.option("--env", help="Environment ID to run tests against (defaults to env's test_environment_id, falling back to itself).")
@click.option("--filter", "filter_name", help="Run only tests whose name matches this string.")
@click.option("--coverage", is_flag=True, help="Print local test coverage per agent and exit (no backend call, no credentials needed).")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON for CI.")
@click.option("--api-url", envvar="CONNIC_API_URL", default=DEFAULT_API_URL, help="connic API URL")
@click.option("--api-key", envvar="CONNIC_API_KEY", default=None, help="connic API key")
@click.option("--project-id", envvar="CONNIC_PROJECT_ID", default=None, help="connic project ID")
def test(env: str | None, filter_name: str | None, coverage: bool, as_json: bool, api_url: str, api_key: str | None, project_id: str | None):
    """
    Run the test suite from ./tests against a connic environment.

    Discovers `.yaml` suites recursively under `tests/`, invokes each agent N
    times in the chosen environment, and asserts on output and tool-call
    traces. Exits non-zero if any test fails.

    With ``--coverage`` runs purely locally: discovers agents, scans their
    test files, and reports the share of each agent's tools that appear in
    ``expected_tool_calls``. Each agent counts equally toward the overall
    percentage; agents without a test file score 0%.

    \b
    Examples:
        connic test                       # Run all tests against the default env
        connic test --env <env-id>        # Run against a specific env
        connic test --filter login        # Run only tests with "login" in the name
        connic test --json                # Machine-readable output for CI
        connic test --coverage            # Static per-agent coverage report
    """
    import json

    if coverage:
        report = _compute_local_coverage(Path("."))
        if as_json:
            click.echo(json.dumps(report, indent=2))
        else:
            _h1("Test Coverage")
            if report.get("error"):
                _fail_and_exit(report["error"])
            _render_coverage(report)
        sys.exit(1 if report.get("error") or any(r.get("parse_error") for r in report["agents"]) else 0)


    import httpx

    # Load credentials from .connic if available.
    connic_file = Path(".connic")
    if connic_file.exists():
        try:
            cfg = json.loads(connic_file.read_text())
            api_key = api_key or cfg.get("api_key")
            project_id = project_id or cfg.get("project_id")
        except Exception:
            pass

    if not api_key or not project_id:
        if not as_json:
            _h1("Test")
        _fail_and_exit("API key and project ID required. Run `connic login`.")

    if not as_json:
        _h1("Test")
        _step("Checking test suites...")
    suite_count, suite_errors = _check_project_suites()
    if suite_errors:
        for error in suite_errors:
            _err(error)
        _fail_and_exit("Fix the test suites above before running tests. `connic lint` checks the whole project.")
    if not suite_count:
        _fail_and_exit("No test suites found in tests/.")
    if not as_json:
        _ok(f"{suite_count} test suite(s) found")

    try:
        tar_data, _, n_tests = _package_project_for_tests(quiet=as_json)
    except ValueError as e:
        _fail_and_exit(str(e))
    if n_tests == 0:
        _fail_and_exit("No tests/ directory found in project — nothing to run.")

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    # Long read timeout: image builds can take several minutes.
    test_timeout = httpx.Timeout(connect=30.0, read=600.0, write=600.0, pool=30.0)
    with httpx.Client(base_url=api_url, headers=headers, timeout=test_timeout) as client:
        # Resolve target env. If no --env given, use the default standard env's
        # test_environment_id, falling back to the env itself.
        if env is None:
            if not as_json:
                _step("Resolving target environment...")
            try:
                envs_resp = client.get(f"/projects/{project_id}/environments")
            except httpx.RequestError as e:
                _fail_and_exit(f"Failed to list environments: {e}", code=2)
            if envs_resp.status_code != 200:
                _fail_and_exit(
                    f"Failed to list environments: {envs_resp.text}",
                    code=_test_api_error_exit_code(envs_resp.status_code),
                )
            envs = envs_resp.json()
            standard = [e for e in envs if e.get("env_type") != "test"]
            default_env = next((e for e in standard if e.get("is_default")), None) or (standard[0] if standard else None)
            if default_env is None:
                _fail_and_exit("No environments found. Create one in the dashboard first.")
            env = default_env.get("test_environment_id") or default_env["id"]
            target_label = default_env.get("name") if env == default_env["id"] else f"{default_env.get('name')}.test_environment_id"
            if not as_json:
                _ok(f"{target_label} ({env})")
        else:
            if not as_json:
                _step(f"Target environment: {env}")

        if not as_json:
            _step("Submitting to backend...")
        try:
            test_run_id = _kickoff_test_run(client, project_id, env, tar_data, test_filter=filter_name)
        except _TestRunSubmissionError as e:
            _fail_and_exit(str(e), code=e.exit_code)
        except httpx.RequestError as e:
            _fail_and_exit(f"Failed to start test run: {e}", code=2)
        if not as_json:
            _ok(f"Test run id: {test_run_id}")

        try:
            result = _poll_test_run(
                client,
                f"/projects/{project_id}/test-runs/{test_run_id}",
                quiet=as_json,
            )
        except RuntimeError as e:
            _fail_and_exit(f"{e}; giving up.", code=2)

        cases = result.get("cases", [])
        if result.get("status") == "failed":
            for c in cases:
                if not c["passed"] and c.get("agent_run_ids"):
                    c["failed_runs"] = _fetch_failed_run_details(client, project_id, c)

    if result["status"] == "error":
        _fail_and_exit(f"Test run errored: {result.get('error') or 'unknown error'}", code=2)

    json_result = {
        "status": result["status"],
        "test_run_id": test_run_id,
        "deployment_id": result.get("deployment_id"),
        "environment_id": env,
        "cases": cases,
    }

    if result["status"] == "cancelled":
        if as_json:
            click.echo(json.dumps(json_result, indent=2))
        else:
            _warn("Test run was cancelled.")
        sys.exit(1)

    if as_json:
        click.echo(json.dumps(json_result, indent=2))
    else:
        _render_test_cases(cases)
        passed_n = sum(1 for c in cases if c["passed"])
        if result.get("deployment_id"):
            _render_dashboard_link(project_id, result["deployment_id"], env)
        summary = f"{passed_n}/{len(cases)} cases passed."
        if result["status"] == "passed":
            _done(summary)
        else:
            click.echo()
            click.secho(f"  ✗ {summary}", fg="red", bold=True)
            click.echo()

    sys.exit(0 if result["status"] == "passed" else 1)


@main.command()
@click.option("--token", envvar="CONNIC_TOKEN", help="Login token (project_id:api_key) from the dashboard")
@click.option("--api-key", envvar="CONNIC_API_KEY", help="connic API key")
@click.option("--project-id", envvar="CONNIC_PROJECT_ID", help="connic project ID")
@click.option("--base-url", envvar="CONNIC_BASE_URL", default=DEFAULT_BASE_URL, help="connic dashboard URL")
@click.option("--api-url", envvar="CONNIC_API_URL", default=DEFAULT_API_URL, help="connic API URL")
def login(token: str | None, api_key: str | None, project_id: str | None, base_url: str, api_url: str):
    """
    Save connic credentials for the current project.

    Creates a .connic file with your API key and project ID.
    Run without options to approve the login in your browser: the
    command prints a link, waits for the approval, and needs no input,
    so coding agents can run it too.

    \b
    Example:
        connic login
        connic login --token <project_id>:<api_key>
        connic login --api-key cnc_xxx --project-id <uuid>
    """
    import json
    import webbrowser

    _h1("Login")

    if token:
        project_id, api_key = _parse_login_token(token)

    if not api_key or not project_id:
        approved = _browser_login(api_url)
        if approved is not None:
            project_id, api_key = approved

    if not api_key or not project_id:
        login_url = f"{base_url}/projects?to=/settings/cli?add=1"

        _step("Opening the connic dashboard to create an API key...")
        _info("If the browser doesn't open, visit:")
        click.secho(f"    {login_url}", fg="cyan", underline=True)

        try:
            webbrowser.open(login_url)
        except Exception:
            pass

        _info("After creating a key, copy the login token and paste it below.")
        click.echo()
        raw_token = click.prompt(click.style("  Login token", fg="yellow"), hide_input=True)
        project_id, api_key = _parse_login_token(raw_token.strip())

    config = _load_project_config()
    preference = config.get("preferred_dev_environment")
    if isinstance(preference, dict) and preference.get("project_id") != project_id:
        config.pop("preferred_dev_environment", None)
    config.update({"api_key": api_key, "project_id": project_id})

    connic_file = Path(".connic")
    connic_file.write_text(json.dumps(config, indent=2))

    _step("Credentials saved to .connic")
    _info(f"API key:  {api_key[:12]}...")
    _info(f"Project:  {project_id}")
    _warn("Remember to add .connic to your .gitignore!")

    _done("Logged in.")


def _browser_login(api_url: str) -> tuple[str, str] | None:
    """Wait for the login to be approved in the dashboard. None means the API predates browser approval."""
    import socket
    import time
    import webbrowser

    api_url = api_url.rstrip("/")
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        try:
            response = client.post(f"{api_url}/cli/login/start", json={"hostname": socket.gethostname()})
        except httpx.RequestError as e:
            _err(f"Could not reach connic: {e}")
            raise SystemExit(1)
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            _err(f"Could not start the login (HTTP {response.status_code}).")
            raise SystemExit(1)
        request = response.json()

        _step("Approve this login in your browser:")
        click.secho(f"    {request['verification_url']}", fg="cyan", underline=True)
        _info(f"Confirmation code: {request['user_code']}")
        try:
            webbrowser.open(request["verification_url"])
        except Exception:
            pass
        _info("Waiting for approval...")

        deadline = time.monotonic() + request["expires_in"]
        interval = request["interval"]
        while time.monotonic() < deadline:
            time.sleep(interval)
            try:
                poll = client.post(f"{api_url}/cli/login/token", json={"device_code": request["device_code"]})
            except httpx.RequestError:
                continue
            if poll.status_code == 200:
                approved = poll.json()
                return approved["project_id"], approved["api_key"]
            if poll.status_code == 429:
                interval += 2
                continue
            error = poll.json().get("error") if poll.status_code == 400 else None
            if error == "authorization_pending":
                continue
            if error == "access_denied":
                _err("The login was denied in the browser.")
                raise SystemExit(1)
            if error != "expired_token":
                _err(f"Login failed (HTTP {poll.status_code}).")
                raise SystemExit(1)
            break

    _err("The login request expired. Run `connic login` again.")
    raise SystemExit(1)


def _parse_login_token(token: str) -> tuple[str, str]:
    """Parse a login token in the format project_id:api_key."""
    if ":" not in token:
        _err("Invalid token format. Expected project_id:api_key")
        raise SystemExit(1)
    project_id, api_key = token.split(":", 1)
    if not project_id or not api_key:
        _err("Invalid token format. Expected project_id:api_key")
        raise SystemExit(1)
    return project_id, api_key


def _local_manifest(root: Path, environment: str | None):
    from contextlib import chdir, redirect_stderr, redirect_stdout
    from io import StringIO

    # Validation messages can contain source excerpts. Keep untrusted values
    # out of machine-readable output, including when a parser warns or fails.
    with chdir(root), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        file_hashes = {}
        states = {}
        valid, _, _ = _validate_project_files(include_apps=True, file_hashes=file_hashes, file_states=states)
        if not valid:
            raise click.ClickException("Invalid deployment files. Check paths, file types and upload limits.")
        loader = ProjectLoader(".", environment=environment, validation_only=True)
        if loader.tools_dir.is_dir():
            loader.discover_tools()
        agents = loader.load_agents() if loader.agents_dir.is_dir() else []
        if loader._load_errors or not agents:
            raise click.ClickException("Invalid agents or tools. Run connic lint locally for details.")
        connectors = loader.load_connectors(agents)
        if loader._load_errors:
            raise click.ClickException("Invalid connectors. Run connic lint locally for details.")
        apps = loader.load_apps(connectors, agents=agents)
        if loader._load_errors:
            raise click.ClickException("Invalid apps. Run connic lint locally for details.")
        _, errors = _test_suite_errors(loader.project_root, {agent.config.name for agent in agents})
        if errors:
            raise click.ClickException("Invalid test suites. Run connic lint locally for details.")
        if _project_files_changed(states):
            raise click.ClickException("Project files changed during validation. Run connic plan again.")
        return loader.compile_manifest(agents, connectors, apps, file_hashes), loader._app_warnings


@main.command()
@click.option("--env", help="Resolve connector and app overrides for this environment name.")
@click.option("--against", type=click.Path(exists=True, file_okay=False, path_type=Path), help="Compare with another local project directory.")
@click.option("--json", "as_json", is_flag=True, help="Print the manifest and changes as JSON.")
def plan(env: str | None, against: Path | None, as_json: bool):
    """Preview local deployment changes without login, uploads or running project code.

    The server still checks environment resources, credentials, permissions and
    plan limits at deployment. Without --env, include every declared environment.
    """
    source = "project"
    try:
        manifest, warnings = _local_manifest(Path.cwd(), env)
        previous = None
        if against is not None:
            source = "baseline"
            previous, _ = _local_manifest(against, env)
    except (OSError, ValueError, click.ClickException) as exc:
        message = exc.message if isinstance(exc, click.ClickException) else "Cannot read project files. Run connic lint locally for details."
        if as_json:
            click.echo(json.dumps({"error": message, "source": source}))
            raise click.exceptions.Exit(1) from None
        raise click.ClickException(f"{source}: {message}") from None

    preview = manifest.preview(previous)
    if as_json:
        click.echo(json.dumps(preview, sort_keys=True))
        return
    _h1("Local deployment plan")
    for warning in warnings:
        _warn(warning)
    _info(f"Manifest {manifest.digest}")
    if previous:
        for change in preview["changes"]:
            fields = f" ({', '.join(change['fields'])})" if change.get("fields") else ""
            _info(f"{change['action']} {change['resource']}/{change['name']}{fields}")
        if not preview["changes"]:
            _info("No changes.")
    else:
        for group in ("agents", "connectors", "apps"):
            _info(f"{group}: {', '.join(sorted(preview[group])) or 'none'}")
        _info(f"{len(preview['files'])} source files")
    _info("Environment resources, credentials, permissions and plan limits are checked at deployment.")


# =============================================================================
# Deploy Command - Upload and deploy to connic cloud
# =============================================================================

def _find_deploy_environment(environments: list[dict], value: str) -> dict:
    matches = [env for env in environments if env["name"] == value]
    if not matches:
        matches = [env for env in environments if env["name"].casefold() == value.casefold()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"More than one environment is named '{value}'. Select an environment ID.")
    match = next((env for env in environments if env["id"] == value), None)
    if match:
        return match
    raise ValueError(f"Environment '{value}' was not found or is not available for deployment.")


def _show_deploy_environments(environments: list[dict]) -> None:
    _table(
        ["Environment", "ID", "Default"],
        [[env["name"], env["id"], "Yes" if env.get("is_default") else ""] for env in environments],
    )


def _choose_deploy_environment(environments: list[dict]) -> dict:
    _step("Available environments:")
    names = [env["name"].casefold() for env in environments]
    labels = []
    for env in environments:
        label = env["name"]
        if names.count(label.casefold()) > 1:
            label += f" ({env['id']})"
        if env.get("is_default"):
            label += " (default)"
        labels.append(label)
    default = next((index for index, env in enumerate(environments) if env.get("is_default")), 0)
    selected = _select_option("Deployment environment", labels, default)
    return environments[selected]


@main.command()
@click.option("--env", help="Target environment name (or ID).")
@click.option("--list", "list_environments", is_flag=True, help="List environments available for deployment and exit.")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation; requires an explicit --env.")
@click.option("--api-url", envvar="CONNIC_API_URL", default=DEFAULT_API_URL, help="connic API URL")
@click.option("--api-key", envvar="CONNIC_API_KEY", default=None, help="connic API key")
@click.option("--project-id", envvar="CONNIC_PROJECT_ID", default=None, help="connic project ID")
@click.option("--skip-tests", is_flag=True, help="Skip deployment tests. Requires deployments.override.")
def deploy(
    env: str | None,
    list_environments: bool,
    yes: bool,
    api_url: str,
    api_key: str | None,
    project_id: str | None,
    skip_tests: bool,
):
    """
    Deploy local agents to connic cloud.
    
    Packages your local agent files and uploads them for deployment.
    Only works for projects without a connected git repository.
    
    Uses credentials from 'connic login' or environment variables.
    
    \b
    Examples:
        connic deploy                       # Select with arrow keys, then confirm
        connic deploy --list                # List available environments
        connic deploy --env staging          # Select an environment by name
        connic deploy --env staging --yes    # Deploy without prompting
    
    \b
    Environment variables:
        CONNIC_API_URL      - API URL (default: https://api.connic.co/v1)
        CONNIC_API_KEY      - Your API key
        CONNIC_PROJECT_ID   - Your project ID
        CONNIC_BASE_URL     - Base URL (default: https://connic.co)
    """
    import base64
    import hashlib

    import httpx
    
    if list_environments and (env or yes):
        raise click.UsageError("Use --list without --env or --yes.")
    if yes and not env:
        raise click.UsageError("--yes requires --env to select the deployment target explicitly.")
    config = _load_project_config()
    api_key = api_key or config.get("api_key")
    project_id = project_id or config.get("project_id")
    
    _h1("Deploy")

    # Validate required config
    if not api_key or not project_id:
        missing = "API key" if not api_key else "Project ID"
        _err(f"{missing} required.")
        _info("Run `connic login` to save your credentials interactively, or set:")
        _info("  CONNIC_API_KEY    — Project Settings → API Keys & MCP Auth → Create Key")
        _info("  CONNIC_PROJECT_ID — Project Settings → General")
        sys.exit(1)

    # Lint before deploying
    if not list_environments:
        _step("Validating project files...")
        if not _run_lint(quiet=True):
            _fail_and_exit("Lint failed. Fix the errors above before deploying.")
        _ok("Lint passed")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Check project status and resolve environment.
    _step("Checking project and environment...")
    try:
        with httpx.Client(base_url=api_url, headers=headers, timeout=30.0) as client:
            resp = client.get(f"/projects/{project_id}")
            if resp.status_code == 401:
                _fail_and_exit("Invalid API key")
            elif resp.status_code == 404:
                _fail_and_exit("Project not found")
            elif resp.status_code != 200:
                _fail_and_exit(f"Failed to get project: {resp.text}")

            project = resp.json()

            if project.get("git_provider"):
                _err("This project has a git repository connected.")
                _info("CLI deploy only works for projects without git.")
                _info("Use git push to deploy, or disconnect git in Project Settings → Git & Environments.")
                sys.exit(1)

            _ok(f"Project: {project['name']}")

            resp = client.get(f"/projects/{project_id}/environments")
            if resp.status_code != 200:
                _fail_and_exit(f"Failed to get environments: {resp.text}")

            environments = resp.json()
            standard_envs = [
                e for e in environments if e.get("env_type") != "test" and e.get("can_deploy", True)
            ]
            if not standard_envs:
                if list_environments:
                    _info("No environments are available for deployment with this API key.")
                    return
                _fail_and_exit("No environments are available for deployment with this API key.")
            if list_environments:
                _show_deploy_environments(standard_envs)
                return

            if env:
                try:
                    target_env = _find_deploy_environment(standard_envs, env)
                except ValueError as exc:
                    _err(str(exc))
                    _info("Available environments:")
                    _show_deploy_environments(standard_envs)
                    sys.exit(1)
            else:
                target_env = _choose_deploy_environment(standard_envs)

            _ok(f"Environment: {target_env['name']}")

    except httpx.ConnectError:
        _fail_and_exit("Failed to connect to connic API")

    # Package files into tarball
    _step("Packaging upload...")
    try:
        tar_data, valid_files = _package_project_files(include_apps=True)
        files_b64 = base64.b64encode(tar_data).decode('utf-8')
        files_hash = hashlib.sha256(tar_data).hexdigest()[:12]

        _ok(f"{len(valid_files)} files, {len(tar_data):,} bytes")

    except ValueError as e:
        _fail_and_exit(str(e))
    except Exception as e:
        _fail_and_exit(f"Failed to package files: {e}")

    click.echo()
    _step("Confirm deployment:")
    _info(f"Project: {project['name']}")
    _info(f"Environment: {target_env['name']} ({target_env['id']})")
    _info(f"Upload: {len(valid_files)} files, {len(tar_data):,} bytes")
    if skip_tests:
        _info("Tests: skipped (--skip-tests)")
    elif target_env.get("deploy_gate_tests_enabled") is False:
        _info("Tests: disabled for this environment")
    else:
        _info("Tests: run when present")
    if not yes and not click.confirm("  Deploy to this environment?", default=False):
        _info("Deployment cancelled.")
        return

    # Upload and create deployment
    _step("Submitting to backend...")
    try:
        with httpx.Client(base_url=api_url, headers=headers, timeout=120.0) as client:
            resp = client.post(
                f"/projects/{project_id}/deploy/upload",
                params={"environment_id": target_env["id"]},
                json={
                    "files_data": files_b64,
                    "files_hash": files_hash,
                    "skip_tests": skip_tests,
                },
            )

            if resp.status_code == 400:
                error = resp.json().get("detail", resp.text)
                _fail_and_exit(error)
            elif resp.status_code != 200:
                _fail_and_exit(f"Failed to create deployment: {resp.text}")

            deployment = resp.json()
            deployment_id = deployment["id"]
            queued = resp.headers.get("x-deployment-queued", "").lower() == "true"

            _ok(f"Deployment id: {deployment_id}")
            if queued:
                _info("Another deployment is currently building; yours will start when a slot is available.")
            if skip_tests:
                _info("--skip-tests was set; the test phase will be skipped server-side.")

            _step("Track your deployment:")
            _info(f"{DEFAULT_BASE_URL}/projects/{project_id}/deployments/{deployment_id}")

            _done("Deployment created.")

    except Exception as e:
        _fail_and_exit(f"Failed to upload: {e}")


if __name__ == "__main__":
    main()
