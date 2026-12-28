import ast
import asyncio
import keyword
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Literal, Optional, Union

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, JsonValue, StrictBool, ValidationInfo, field_validator, model_validator

from ._prompt_cache import BYOK_PROMPT_CACHES, CACHE_DURATION_PATTERN, MANAGED_PROMPT_CACHES
from .app_schema import (
    _RESERVED_LOOKUP_NAMES,
    AGENT_NAMES,
    APP_KEY_PATTERN,
    WILDCARD,
    AgentAccess,
    AppLookup,
    Rule,
    _check_rule,
    check_lookups,
    normalize_folders,
)
from .decisions import DECISION_MODEL, Confidence, Options, Text, resolve_decision
from .workflow import workflow_agents


class AgentType(str, Enum):
    """Agent execution type."""
    LLM = "llm"           # Standard LLM agent (default)
    WORKFLOW = "workflow"
    SEQUENTIAL = "sequential"  # Legacy chain of agents
    TOOL = "tool"         # Direct tool execution


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolFile:
    """A file returned by a custom tool.

    Set exactly one of ``data`` or ``uri``. ``size_bytes`` is inferred for
    inline ``data`` and may be supplied for referenced files.
    """

    mime_type: str
    name: str | None = None
    size_bytes: int | None = None
    data: bytes | None = None
    uri: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mime_type, str) or not self.mime_type:
            raise ValueError("mime_type must be a non-empty string")
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise ValueError("name must be a non-empty string when provided")
        if self.size_bytes is not None and (
            isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0
        ):
            raise ValueError("size_bytes must be a non-negative integer when provided")
        if self.data is not None and not isinstance(self.data, bytes):
            raise TypeError("data must be bytes")
        if self.uri is not None and (not isinstance(self.uri, str) or not self.uri):
            raise ValueError("uri must be a non-empty string when provided")
        sources = sum(source is not None for source in (self.data, self.uri))
        if sources != 1:
            raise ValueError("ToolFile requires exactly one of data or uri")

        if self.data is not None:
            actual_size = len(self.data)
            if self.size_bytes is None:
                object.__setattr__(self, "size_bytes", actual_size)
            elif self.size_bytes != actual_size:
                raise ValueError("size_bytes must match the data length")


class StopProcessing(Exception):
    """
    Raise this in middleware or in tools to gracefully stop the run
    and return a custom response string. The run is marked completed, not failed.
    Pass publish_outbound=False to skip outbound connector delivery for this run.

    Middleware example:
        async def before(content, context: dict):
            if not _is_authenticated(content):
                raise StopProcessing("Authentication required", publish_outbound=False)
            return content

    Tool example:
        from connic import StopProcessing

        def refund_order(order_id: str, context: dict) -> str:
            if not context.get("refunds_enabled"):
                raise StopProcessing("Refunds are disabled for this account")
            return "Refund processed"
    """
    def __init__(self, response: str, *, publish_outbound: bool = True):
        self.response = response
        self.publish_outbound = publish_outbound
        super().__init__(response)


class AbortTool(Exception):
    """
    Raise this in a tool hook's before() to skip tool execution and return
    a custom result. Unlike StopProcessing (which aborts the entire run),
    AbortTool only skips the current tool call. The returned result is passed
    back to the LLM as if the tool had executed normally, but the tool
    execution is marked as an error in traces.

    Hook example:
        from connic import AbortTool

        async def before(tool_name: str, params: dict, context: dict) -> dict:
            if tool_name == "db_delete" and not context.get("is_admin"):
                raise AbortTool({"error": "Only admins can delete records"})
            return params
    """
    def __init__(self, result: str | dict):
        self.result = result
        super().__init__(str(result))


class ReplaceParams:
    """
    Return this from a tool hook's before() to replace the tool's parameters
    entirely. A plain dict is merged into the original parameters, so it can
    add or change keys but never remove one.

    Hook example:
        from connic import ReplaceParams

        async def before(tool_name: str, params: dict, context: dict) -> ReplaceParams:
            if "orderId" in params:
                params["order_id"] = params.pop("orderId")
            return ReplaceParams(params)
    """
    def __init__(self, params: dict):
        self.params = params


class TransferCall(Exception):
    """
    Raise this in a voice agent's tool or tool hook to transfer the caller to
    a phone number. Speech that is already playing finishes first. The number
    must be one of the voice connector's transfer numbers.

    Tool example:
        from connic import TransferCall

        def transfer_to_sales(context: dict) -> str:
            raise TransferCall("+4930123456789")
    """
    def __init__(self, number: str):
        if not isinstance(number, str) or not re.fullmatch(r"\+[1-9][0-9]{1,14}", number):
            raise ValueError("TransferCall requires an E.164 phone number, such as +4930123456789")
        self.number = number
        super().__init__(f"Transfer the call to {number}")


class Middleware(BaseModel):
    """
    Middleware functions that run before and after agent execution.
    
    Middleware files are Python modules in the middleware/ directory,
    named after the agent they apply to (e.g., middleware/assistant.py).
    
    The 'before' middleware receives a dict representing the user message
    and a shared context dict. You can inspect/modify the content and attach
    documents or images. The context dict is pre-populated with system metadata
    (run_id, agent_name, connector_id, timestamp) and you can add your own
    values. Values set on context are available in prompts via {var} syntax
    and in tools that declare a ``context`` parameter.

    The 'cleanup' middleware runs last, once the run has ended, whether it
    completed, failed, timed out or was cancelled. It receives a ``run`` dict
    with ``status`` ("completed", "failed" or "cancelled"), ``error`` and
    ``output``. Its errors are logged and never change the run's status.

    Example middleware file:
        async def before(content: dict, context: dict) -> dict:
            # content = {"role": "user", "parts": [...]}
            # Each part is either {"text": "..."} or {"data": bytes, "mime_type": "..."}
            #
            # context is a shared mutable dict for this run:
            #   - Pre-populated: run_id, agent_name, connector_id, timestamp
            #   - Add your own values to pass data to prompts and tools
            context["user_name"] = "Peter"
            context["user_id"] = 123
            return content
        
        async def after(response: str, context: dict) -> str:
            # context contains everything: system fields, your values from before(),
            # any values set by tools, plus token_usage and duration_ms
            return response

        async def cleanup(run: dict, context: dict) -> None:
            if run["status"] != "completed":
                print(f"Run ended with {run['status']}: {run['error']}")
    """
    before: Optional[Callable[..., Any]] = None
    after: Optional[Callable[..., Any]] = None
    cleanup: Optional[Callable[..., Any]] = None

    class Config:
        arbitrary_types_allowed = True


class ToolHook(BaseModel):
    """
    Hook functions that run before and after tool execution for an agent.

    Hook files are Python modules in the hooks/ directory,
    named after the agent they apply to (e.g., hooks/assistant.py).

    The 'before' hook receives the tool name, a dict of parameters that will
    be passed to the tool, and an optional shared context dict. It can modify
    params, raise AbortTool to skip the tool, or raise StopProcessing to
    abort the entire run.

    The 'after' hook receives the tool name, the original params, the tool's
    result, and an optional context dict. It can modify the result.

    Example hook file (hooks/assistant.py):
        from connic import AbortTool

        async def before(tool_name: str, params: dict, context: dict) -> dict:
            if tool_name == "db_delete" and not context.get("is_admin"):
                raise AbortTool({"error": "Only admins can delete records"})
            return params

        async def after(tool_name: str, params: dict, result, context: dict):
            return result
    """
    before: Optional[Callable[..., Any]] = None
    after: Optional[Callable[..., Any]] = None

    class Config:
        arbitrary_types_allowed = True


class RetryOptions(BaseModel):
    """Retry LLM request failures and non-LLM operations within their attempt budgets."""
    attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        description=(
            "Maximum ordinary attempts for the model being retried or a non-LLM operation, including the "
            "first attempt; with a fallback, the primary is tried once and this budget applies "
            "to the fallback. One context-compression repair request is separate (max: 10)"
        ),
    )
    attempt_timeout: float = Field(
        default=120,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Maximum total duration of each LLM request in seconds, including its entire stream; "
            "capped by the remaining run time. Ignored by non-LLM agents"
        ),
    )
    initial_delay: float = Field(default=10, ge=0, le=300, description="Initial retry delay in seconds")
    max_delay: int = Field(default=30, ge=1, le=300, description="Maximum generated backoff in seconds (max: 300s)")
    rerun_middleware: bool = Field(
        default=False,
        description="Re-execute 'before' middleware on tool and workflow retries. Ignored by LLM agents.",
    )


class VoiceTurnDetectionConfig(BaseModel):
    """Detection of when the caller has finished speaking."""
    model_config = ConfigDict(extra="forbid")

    silence_ms: Optional[int] = Field(
        default=None, gt=0,
        description="Silence duration before ending a speech turn, in milliseconds. Omit for 500 ms.",
    )


class VoiceInterruptionConfig(BaseModel):
    """Whether caller speech interrupts the current spoken response."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    min_speech_ms: Optional[int] = Field(
        default=None, ge=0, le=5000,
        description="How long the caller must speak while the agent talks before the agent stops, in milliseconds. Omit for 500 ms.",
    )


class VoiceConfig(BaseModel):
    """Spoken interaction settings for a native realtime LLM agent."""
    model_config = ConfigDict(extra="forbid")

    voice: Optional[str] = Field(default=None, min_length=1, description="Voice ID supported by the selected provider.")
    language: Optional[str] = Field(default=None, min_length=1, description="Preferred conversation language.")
    transcription_model: Optional[str] = Field(
        default=None, min_length=1,
        description="Input transcription model for OpenAI, or transcription deployment name for Azure. Omit to disable input transcription for these providers.",
    )
    greeting: Optional[str] = Field(default=None, min_length=1, description="Opening greeting. Omit to let the caller speak first.")
    thinking_sound: bool = Field(
        default=True,
        description="Play a quiet repeating indicator during tool waits or provider-reported background work. Pauses while the user or agent speaks.",
    )
    hang_up_allowed: bool = Field(default=True, description="Allow the agent to end the call.")
    press_keys_allowed: bool = Field(
        default=True,
        description="Allow the agent to press phone keys with the press_keys tool, such as to choose options in a phone menu.",
    )
    wait_on_hold_allowed: bool = Field(
        default=False,
        description=(
            "Allow the agent to wait on hold with the wait_on_hold tool. While it waits, connic listens for a person "
            "to answer and the voice model gets no audio."
        ),
    )
    max_hold_seconds: Optional[int] = Field(
        default=None, gt=0, le=3600,
        description="End the call once the agent has waited on hold this long. Omit to wait until the run's time limit.",
    )
    turn_detection: Optional[VoiceTurnDetectionConfig] = None
    interruptions: Optional[VoiceInterruptionConfig] = None
    idle_timeout_seconds: Optional[int] = Field(
        default=None, gt=0,
        description="End the voice session after this many seconds of conversational inactivity.",
    )
    keypad: Optional[Dict[str, str]] = Field(
        default=None,
        description="Map keypad keys (0-9, *, #) to tools listed in tools. A key press runs its tool directly, without a model turn.",
    )

    @field_validator("keypad", mode="before")
    @classmethod
    def validate_keypad(cls, value):
        # YAML reads unquoted digit keys as integers.
        if isinstance(value, dict):
            value = {str(key): tool for key, tool in value.items()}
            invalid = [key for key in value if len(key) != 1 or key not in "0123456789*#"]
            if invalid:
                raise ValueError(f"keypad keys must be 0-9, * or #, got: {', '.join(invalid)}")
        return value

    @model_validator(mode="after")
    def validate_hold(self):
        if self.max_hold_seconds is not None and not self.wait_on_hold_allowed:
            raise ValueError("max_hold_seconds requires wait_on_hold_allowed: true")
        return self


def resolve_voice_model(model: str) -> tuple[Literal["connic", "openai", "azure", "gemini", "vertex_ai"], str]:
    """Resolve the native realtime providers supported by connic voice."""
    provider, _, model_name = model.partition("/")
    if model_name and (
        provider == "connic" or provider == "openai" or provider == "azure"
        or provider == "gemini" or provider == "vertex_ai"
    ):
        return provider, model_name
    raise ValueError(
        "voice_config requires a connic/, openai/, azure/, gemini/, or vertex_ai/ provider prefix "
        "followed by a model or deployment name."
    )


def model_choices(model: Union[str, List[Union[str, Dict[str, str]]], None]) -> List[tuple[str, Optional[str]]]:
    """An agent's model setting as (model, condition) pairs in the order they are checked; the last has no condition."""
    if isinstance(model, list):
        return [next(iter(entry.items())) if isinstance(entry, dict) else (entry, None) for entry in model]
    return [(model, None)] if model else []


def _prompt_cache_capabilities(model: str) -> dict | None:
    if model.startswith("connic/"):
        return MANAGED_PROMPT_CACHES.get(model)
    return next((data for pattern, data in BYOK_PROMPT_CACHES.items() if re.fullmatch(pattern, model)), None)


class PromptCacheConfig(BaseModel):
    """Controls the reusable prefix of a text agent's model requests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    boundary: Literal["auto", "static", "system", "conversation", "none"] = "auto"
    duration: str = Field(default="default", strict=True, pattern=rf"^(?:default|{CACHE_DURATION_PATTERN})$")

    @property
    def automatic(self) -> bool:
        return self.boundary == "auto" and self.duration == "default"

    @model_validator(mode="after")
    def validate_duration(self):
        if self.boundary == "none" and self.duration != "default":
            raise ValueError("prompt_cache.duration requires a cache boundary other than none")
        return self

    def validate_model(self, model: str) -> None:
        self.validate_capabilities(model, _prompt_cache_capabilities(model))

    def validate_capabilities(self, model: str, capabilities: dict | None) -> None:
        if self.automatic:
            return
        if not capabilities:
            raise ValueError(f"{model} does not support explicit prompt_cache settings")
        if self.boundary not in capabilities["boundaries"]:
            raise ValueError(f"{model} does not support prompt_cache.boundary {self.boundary}")
        durations = capabilities["durations"]
        if self.duration != "default" and self.duration not in durations:
            raise ValueError(f"{model} supports prompt_cache.duration of {', '.join(durations)} or default")

    def effective(self, model: str) -> dict[str, str]:
        duration = self.duration
        if duration == "default" and self.boundary != "none":
            if capabilities := _prompt_cache_capabilities(model):
                duration = capabilities["default_duration"]
        return {"boundary": self.boundary, "duration": duration}


class SessionConfig(BaseModel):
    """
    Persistent conversation history and browser profile configuration.

    Without a key, all runs of the agent share one session. A context or input
    key creates a separate session for each resolved value.

    Example YAML:
        session:
          key: context.telegram_chat_id
          ttl: 86400
    """
    key: Optional[str] = Field(
        default=None, min_length=1,
        description="Dot-path expression to resolve session ID. "
                    "Prefix with 'context.' to read from middleware context, "
                    "or 'input.' to read from the raw payload. "
                    "Omit to share one session across all runs of this agent."
    )
    ttl: Optional[int] = Field(
        default=None, ge=60,
        description="Session time-to-live in seconds. Sessions not updated within "
                    "this period expire and are deleted. "
                    "When not set, sessions never expire."
    )
    history: bool = Field(
        default=True, strict=True,
        description="Reuse conversation history across runs in this session.",
    )
    files: bool = Field(
        default=True, strict=True,
        description="Include files from earlier runs in the reused history. "
                    "When false, each earlier file is replaced with a short note.",
    )
    browser: bool = Field(
        default=True, strict=True,
        description="Reuse browser cookies and local storage across runs in this session.",
    )

    @field_validator('key')
    @classmethod
    def validate_key_prefix(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        if not v.startswith("context.") and not v.startswith("input."):
            raise ValueError(
                f"Invalid session key '{v}'. Must start with 'context.' or 'input.' "
                "(e.g., 'context.chat_id' or 'input.user_id')."
            )
        parts = v.split(".", 1)
        if len(parts) < 2 or not parts[1]:
            raise ValueError(
                f"Invalid session key '{v}'. Must specify a field after the prefix "
                "(e.g., 'context.chat_id')."
            )
        return v


class SessionHistoryCompactionConfig(BaseModel):
    """
    Stored session-history compaction for long-running conversations.
    """
    model_config = ConfigDict(extra="forbid")

    interval: Optional[int] = Field(
        default=None,
        ge=1,
        description="Compact older stored session history after this many runs.",
    )
    keep_recent_runs: int = Field(
        default=1,
        ge=0,
        description="Number of recent runs to keep unsummarized during stored session-history compaction.",
    )


class ContextCompressionConfig(BaseModel):
    """
    Context compression configuration for long-running LLM sessions.

    When enabled, the runner recovers from provider context-window errors by
    compressing older history and oversized tool results, then retrying.

    On voice agents, the voice provider drops the oldest part of a long call.
    Only enabled and max_prompt_tokens apply to them.

    Example YAML:
        context_compression:
          enabled: true
          model: connic/gpt-5.6-luna
          keep_recent_messages: 12
          session_history:
            interval: 4
            keep_recent_runs: 1
          max_prompt_tokens: 100000
    """
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Enable context compression for this LLM agent.")
    model: Optional[str] = Field(
        default=None,
        description="Model used to produce context and stored-history compression summaries. Defaults to the agent model.",
    )
    max_prompt_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional prompt-token budget. Uses model-reported usage from prior calls to compress before a later call.",
    )
    keep_recent_messages: int = Field(
        default=8,
        ge=1,
        description="Number of recent messages to keep verbatim when compression runs.",
    )
    session_history: Optional[SessionHistoryCompactionConfig] = Field(
        default=None,
        description="Optional compaction for stored session history between runs.",
    )


class SandboxConfig(BaseModel):
    """
    Sandbox configuration: the agent runs Python code with the run_code tool.

    The code runs in a sandbox without network, file system or packages beyond
    the standard library. It can call the agent's file tools. With tool code mode,
    it can call all the agent's tools that don't need approval or show a UI.

    Example YAML:
        sandbox:
          enabled: true
          tool_code_mode: true
    """
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Add the run_code tool, which runs Python code in a sandbox.")
    tool_code_mode: bool = Field(
        default=False,
        description="The agent calls its tools as functions inside run_code instead of as separate tools. "
                    "Tools that need approval or show a UI stay separate tools.",
    )

    @model_validator(mode="after")
    def validate_tool_code_mode(self):
        if self.tool_code_mode and not self.enabled:
            raise ValueError("sandbox.tool_code_mode requires the sandbox to be enabled")
        return self


class ConcurrencyConfig(BaseModel):
    """
    Key-based concurrency control for agent runs.

    Ensures only one run per unique key value is active at a time.
    The key is extracted from the trigger payload using dot-notation.

    Example YAML:
        concurrency:
          key: "process_id"
          on_conflict: queue
    """
    key: str = Field(..., min_length=1, description="Dot-path to extract concurrency key from trigger payload (e.g., 'process_id', 'data.customer_id')")
    on_conflict: Literal["queue", "drop", "coalesce"] = Field(
        default="queue",
        description=(
            "'queue' waits for active run to finish; 'drop' cancels the new run immediately; "
            "'coalesce' keeps at most one waiting run per key, replaced by newer events"
        )
    )


class CollectionPermissions(BaseModel):
    """Per-collection permission overrides for database access control."""
    prevent_delete: Optional[bool] = Field(
        default=None,
        description="If true, db_delete is blocked for this collection. Inherits global setting if None."
    )
    prevent_write: Optional[bool] = Field(
        default=None,
        description="If true, db_insert, db_update, and db_upsert are blocked for this collection. Inherits global setting if None."
    )


class DatabaseAccessConfig(BaseModel):
    """
    Access control configuration for database tools.

    Example YAML (simple - flat list, global flags apply to all):
        database:
          collections: [orders, customers]
          prevent_delete: true
          prevent_write: false

    Example YAML (advanced - per-collection overrides):
        database:
          prevent_delete: true
          prevent_write: false
          collections:
            orders:
              prevent_write: true
            customers: {}
            logs:
              prevent_delete: false
    """
    collections: Optional[Dict[str, CollectionPermissions]] = Field(
        default=None,
        description="Restrict access to these collections only. None means all collections are accessible. "
                    "After YAML parsing, this is always a dict mapping collection names to their permissions."
    )
    prevent_delete: bool = Field(
        default=False,
        description="If true, db_delete is blocked for all collections (can be overridden per collection)."
    )
    prevent_write: bool = Field(
        default=False,
        description="If true, db_insert, db_update, and db_upsert are blocked for all collections (can be overridden per collection)."
    )


class NamespacePermissions(BaseModel):
    """Per-namespace permission overrides for retrieval access control."""
    prevent_delete: Optional[bool] = Field(
        default=None,
        description="If true, retrieval_delete is blocked for this namespace. Inherits global setting if None."
    )
    prevent_write: Optional[bool] = Field(
        default=None,
        description="If true, retrieval_store is blocked for this namespace. Inherits global setting if None."
    )


class RetrievalAccessConfig(BaseModel):
    """
    Access control configuration for retrieval tools.

    Example YAML (simple - flat list, global flags apply to all):
        retrieval:
          namespaces: [products, faq]
          prevent_delete: true
          prevent_write: false

    Example YAML (advanced - per-namespace overrides):
        retrieval:
          prevent_delete: true
          prevent_write: false
          namespaces:
            products:
              prevent_write: true
            faq: {}
    """
    namespaces: Optional[Dict[str, NamespacePermissions]] = Field(
        default=None,
        description="Restrict access to these namespaces only. None means all namespaces are accessible. "
                    "After YAML parsing, this is always a dict mapping namespace names to their permissions."
    )
    prevent_delete: bool = Field(
        default=False,
        description="If true, retrieval_delete is blocked for all namespaces (can be overridden per namespace)."
    )
    prevent_write: bool = Field(
        default=False,
        description="If true, retrieval_store is blocked for all namespaces (can be overridden per namespace)."
    )


class FolderPermissions(BaseModel):
    """Per-folder permission overrides for file access control."""
    prevent_delete: Optional[bool] = Field(
        default=None,
        description="If true, file_delete is blocked in this folder. Inherits global setting if None."
    )
    prevent_write: Optional[bool] = Field(
        default=None,
        description="If true, file_write, file_patch and file_update are blocked in this folder. Inherits global setting if None."
    )
    session_only: Optional[bool] = Field(
        default=None,
        description="If true, the agent only sees files written in its current session in this folder. "
                    "Inherits global setting if None."
    )


class FilesAccessConfig(BaseModel):
    """
    Access control configuration for file tools.

    Folders match everything below them: "invoices" covers "invoices/2026/acme.pdf".

    Example YAML (simple - flat list, global flags apply to all):
        files:
          folders: [invoices, exports]
          prevent_delete: true

    Example YAML (advanced - per-folder overrides):
        files:
          session_only: true
          folders:
            uploads: {}
            templates:
              session_only: false
              prevent_write: true
    """
    folders: Optional[Dict[str, FolderPermissions]] = Field(
        default=None,
        description="Restrict access to these folders and everything below them. None means the whole file tree "
                    "is accessible. After YAML parsing, this is always a dict mapping folder paths to their permissions."
    )
    prevent_delete: bool = Field(
        default=False,
        description="If true, file_delete is blocked for all folders (can be overridden per folder)."
    )
    prevent_write: bool = Field(
        default=False,
        description="If true, file_write, file_patch and file_update are blocked for all folders (can be overridden per folder)."
    )
    session_only: bool = Field(
        default=False,
        description="If true, the agent only sees files written in its current session (can be overridden per "
                    "folder). Requires session to be configured."
    )

    @field_validator("folders")
    @classmethod
    def _normalize_folders(cls, folders: Optional[Dict[str, FolderPermissions]]):
        return normalize_folders(folders)


def _legacy_database_rules(prevent_delete: bool, prevent_write: bool, _session_only: bool) -> Dict[str, str]:
    rules = {"read": "true"}
    if not prevent_write:
        rules.update(insert="true", update="true")
    if not prevent_delete:
        rules["delete"] = "true"
    return rules


def _legacy_retrieval_rules(prevent_delete: bool, prevent_write: bool, _session_only: bool) -> Dict[str, str]:
    rules = {"search": "true"}
    if not prevent_write:
        rules["store"] = "true"
    if not prevent_delete:
        rules["delete"] = "true"
    return rules


def _legacy_file_rules(prevent_delete: bool, prevent_write: bool, session_only: bool) -> Dict[str, str]:
    stored = "file.session_id == session.id" if session_only else "true"
    rules = {"read": stored}
    if not prevent_write:
        rules.update(write="session.id != null" if session_only else "true", update=stored)
    if not prevent_delete:
        rules["delete"] = stored
    return rules


_LEGACY_FLAGS = ("prevent_delete", "prevent_write", "session_only")


def _legacy_scopes(config: Any, entries_field: str, rules_for: Callable[..., Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    """The rules of a deprecated database, files or retrieval setting, per entry; "*" when it lists none."""
    if config is None:
        return {WILDCARD: rules_for(False, False, False)}
    defaults = [getattr(config, flag, False) for flag in _LEGACY_FLAGS]
    entries = getattr(config, entries_field)
    if entries is None:
        return {WILDCARD: rules_for(*defaults)}
    return {
        name: rules_for(*(
            default if getattr(overrides, flag, None) is None else getattr(overrides, flag)
            for flag, default in zip(_LEGACY_FLAGS, defaults)
        ))
        for name, overrides in entries.items()
    }


class GuardrailResult(BaseModel):
    """
    Result returned by a guardrail check function.

    Custom guardrails return this from their ``check()`` function.

    Example::

        from connic import GuardrailResult

        def check(content: str, context: dict) -> GuardrailResult:
            if "bad" in content:
                return GuardrailResult(passed=False, message="Content policy violation")
            return GuardrailResult(passed=True)
    """
    passed: bool
    message: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


_GUARDRAIL_OPTIONS = {
    "entities", "patterns", "provider", "categories", "threshold", "languages", "sensitivity",
    "similarity_threshold", "allowed_domains", "allowed_topics", "blocked_topics", "context",
    "off_topic_message", "rejection_message", "fail_run",
}
_RULE_ROOTS = {"context", "param", "input", "output"}
_DECISION_OPTIONS = {"check", "use", "classify", "score", "options", "levels"}


class GuardrailRule(BaseModel):
    """
    A single guardrail rule within a guardrails configuration.

    Example YAML::

        - type: prompt_injection
          mode: block
        - type: pii
          mode: redact
          entities: [email, phone, ssn]
        - check: Does this request need legal review?
          mode: review
        - use: triage.spam
          mode: warn
    """
    model_config = ConfigDict(extra="forbid")

    type: str = Field(default="condition", description="Built-in or custom guardrail, decision or condition")
    mode: str = Field(default="block", description="Action on violation: block, warn, review or redact (PII only)")
    name: Optional[str] = Field(default=None, description="Name of the custom guardrail file (only for type=custom)")
    config: Dict[str, Any] = Field(default_factory=dict, description="Type-specific configuration options")
    condition: Rule | None = None
    check: Text | None = None
    classify: Text | None = None
    options: Options | None = None
    score: Text | None = None
    levels: list[str] | None = None
    use: Text | None = None
    when: Rule | None = None
    model: Text | None = None
    min_confidence: Confidence | None = None
    on_uncertain: Literal["allow", "warn", "block", "review"] | None = None
    on_rejection: Literal["block", "rewrite", "fail", "continue"] | None = None
    max_rewrites: int = Field(default=1, ge=1)
    timeout: int | None = Field(default=None, ge=30, le=604800)
    message: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_rule(cls, raw):
        if not isinstance(raw, dict):
            return raw
        data = dict(raw)
        if any(data.get(key) is not None for key in _DECISION_OPTIONS):
            data.setdefault("type", "decision")
        if not isinstance(data.get("config", {}), dict):
            return data
        config = dict(data.get("config", {}))
        for key in data.keys() & _GUARDRAIL_OPTIONS:
            if key in config:
                raise ValueError(f"Set '{key}' once, outside config")
            config[key] = data.pop(key)
        if data.get("type") in BUILTIN_GUARDRAIL_TYPES:
            if "model" in config:
                if data.get("model") is not None and data["model"] != config["model"]:
                    raise ValueError("Guardrail model conflicts with config.model")
                data["model"] = config["model"]
            if data.get("model") is not None:
                config["model"] = data["model"]
        data["config"] = config
        return data

    @field_validator('mode')
    @classmethod
    def validate_mode(cls, v: str) -> str:
        allowed = {"block", "warn", "redact", "review"}
        if v not in allowed:
            raise ValueError(f"Invalid guardrail mode '{v}'. Must be one of: {', '.join(sorted(allowed))}")
        return v

    @property
    def requires_review(self) -> bool:
        return self.mode == "review" or self.on_uncertain == "review"

    def resolve_decision(self, definitions: dict[str, dict]) -> dict:
        spec = self.model_dump(include=_DECISION_OPTIONS | {"model"}, exclude_none=True)
        data = resolve_decision(spec, definitions)
        if data.get("by") == "human":
            raise ValueError("Use mode: review to ask a human to review a guardrail")
        if "check" not in data["questions"]["answer"] and self.when is None:
            raise ValueError("classify and score rules require a 'when' expression")
        return data

    @model_validator(mode="after")
    def _validate_rule(self, info: ValidationInfo):
        if self.type == "custom" and not self.name:
            raise ValueError("Custom guardrails require a 'name' field pointing to the guardrail file")
        if self.mode == "redact" and self.type not in ("pii", "pii_leakage"):
            raise ValueError("Mode 'redact' is only supported for 'pii' and 'pii_leakage' guardrails")
        if self.type == "decision":
            if self.use is None:
                self.resolve_decision({})
                if self.on_uncertain and self.min_confidence is None:
                    raise ValueError("on_uncertain requires min_confidence")
            elif any(getattr(self, key) is not None for key in _DECISION_OPTIONS - {"use"}) or self.use.count(".") != 1:
                raise ValueError("use requires a single decision-name.question reference")
            elif info.context is not None and "decisions" in info.context:
                definition = self.resolve_decision(info.context["decisions"])
                if self.min_confidence is None:
                    self.min_confidence = definition.get("min_confidence", {}).get("answer")
                if self.on_uncertain is None:
                    self.on_uncertain = definition.get("on_uncertain", {}).get("answer")
                if self.on_uncertain and self.min_confidence is None:
                    raise ValueError(f"on_uncertain requires min_confidence for '{self.use}'")
            if self.when is not None:
                _check_rule(self.when, "when", _RULE_ROOTS | {"value", "probability", "confidence", "uncertain"}, access_rule=False)
        elif any(getattr(self, key) is not None for key in _DECISION_OPTIONS | {"when"}):
            raise ValueError("Use a decision or a guardrail type, not both")
        elif self.type == "condition":
            if self.condition is None and self.mode != "review":
                raise ValueError("A guardrail needs a type, decision or condition")
            if self.min_confidence is not None or self.on_uncertain or self.model:
                raise ValueError("A condition-only rule cannot take decision settings")
        elif self.type not in BUILTIN_GUARDRAIL_TYPES:
            raise ValueError(f"Unknown guardrail type '{self.type}'. Available types: {', '.join(sorted(BUILTIN_GUARDRAIL_TYPES))}")
        elif self.model == DECISION_MODEL:
            if self.type not in {"topic_restriction", "relevance"}:
                raise ValueError(f"{self.type} does not support a decision model")
            if self.type == "topic_restriction" and not (self.config.get("allowed_topics") or self.config.get("blocked_topics")):
                raise ValueError("topic_restriction needs allowed_topics or blocked_topics for a decision model")
            if self.on_uncertain and self.min_confidence is None:
                raise ValueError("on_uncertain requires min_confidence")
        elif self.min_confidence is not None or self.on_uncertain:
            raise ValueError("Confidence settings require a decision model")
        return self


BUILTIN_GUARDRAIL_TYPES = {
    "prompt_injection", "pii", "moderation", "topic_restriction", "regex", "custom",
    "pii_leakage", "system_prompt_leakage", "relevance", "data_exfiltration",
}


class GuardrailsConfig(BaseModel):
    """
    Input and output guardrails configuration for an agent.

    Example YAML::

        guardrails:
          input:
            - type: prompt_injection
              mode: block
            - type: pii
              mode: redact
          output:
            - type: moderation
              mode: block
            - type: system_prompt_leakage
              mode: block
    """
    model_config = ConfigDict(extra="forbid")

    input: List[GuardrailRule] = Field(default_factory=list, description="Guardrails applied to agent input before execution")
    output: List[GuardrailRule] = Field(default_factory=list, description="Guardrails applied to agent output after execution")
    tools: dict[Text, list[GuardrailRule]] = Field(default_factory=dict)
    run_after_on_block: bool = Field(default=True, description="Whether 'after' middleware runs when an input guardrail blocks the request")

    def rules(self):
        yield from (("input", rule) for rule in self.input)
        yield from (("output", rule) for rule in self.output)
        for rules in self.tools.values():
            yield from (("tools", rule) for rule in rules)

    @model_validator(mode="after")
    def validate_rules(self):
        modes = {"input": ("block",), "output": ("block", "rewrite"), "tools": ("fail", "continue")}
        for scope, rule in self.rules():
            if scope == "tools" and rule.mode == "redact":
                raise ValueError("Tool guardrails cannot redact tool parameters")
            if rule.on_rejection is not None and rule.on_rejection not in modes[scope]:
                raise ValueError(f"guardrails.{scope}.on_rejection must be {' or '.join(modes[scope])}")
            if rule.on_rejection is not None and not rule.requires_review and not rule.use:
                raise ValueError("on_rejection requires a review")
            if rule.max_rewrites != 1 and rule.on_rejection != "rewrite":
                raise ValueError("max_rewrites requires on_rejection: rewrite")
            if rule.requires_review and rule.on_rejection is None:
                rule.on_rejection = modes[scope][0]
            if rule.condition is not None:
                if scope == "tools":
                    try:
                        ast.parse(rule.condition, mode="eval")
                    except SyntaxError as exc:
                        raise ValueError(f"Invalid condition syntax '{rule.condition}': {exc}") from exc
                else:
                    _check_rule(rule.condition, "condition", _RULE_ROOTS, access_rule=False)
        return self


class ToolSearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rerank_model: Text | None = None


class CustomGuardrail(BaseModel):
    """A loaded custom guardrail check function."""
    name: str
    check: Callable[..., Any]
    is_async: bool = False

    class Config:
        arbitrary_types_allowed = True


class ApprovalInput(BaseModel):
    """A generated tool that collects human input as its result."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(description="Tool description explaining when the agent should request this input")
    label: str = Field(max_length=200, description="Label shown above the required text input")
    sensitive: bool = Field(default=False, strict=True, description="Protect the response in storage and logs")
    params: List[Dict[str, Literal["str", "int", "float", "bool"]]] = Field(
        default_factory=list,
        description="Required tool parameters as one-key mappings from names to scalar types",
    )

    @field_validator("prompt", "label")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("approval input prompt and label must be non-empty strings")
        return value

    @field_validator("params")
    @classmethod
    def _validate_params(cls, entries):
        names = set()
        for entry in entries:
            if len(entry) != 1:
                raise ValueError("approval input parameter entry must have exactly one key")
            name = next(iter(entry))
            if not name.isascii() or not name.isidentifier() or keyword.iskeyword(name):
                raise ValueError("approval input parameter names must be valid identifiers")
            if name == "context":
                raise ValueError("approval input parameter 'context' is reserved")
            if name in names:
                raise ValueError(f"Duplicate approval input parameter name: {name}")
            names.add(name)
        return entries

    def parameters_schema(self) -> Dict[str, Any]:
        """Return the JSON Schema for the generated tool's arguments."""
        types = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}
        properties = {
            name: {"type": types[param_type]}
            for entry in self.params
            for name, param_type in entry.items()
        }
        return {
            "type": "object",
            "properties": properties,
            **({"required": list(properties)} if properties else {}),
            "additionalProperties": False,
        }


class ApprovalConfig(BaseModel):
    """
    Human-in-the-loop approval configuration.

    When set on an agent, the specified tools will require human approval
    before execution. The agent run pauses until a human approves or rejects
    the tool call (or the timeout expires).

    Each tool entry is either a plain string (always requires approval) or a
    mapping ``{tool_ref: condition}`` where the condition is evaluated at call
    time using ``param.*`` (tool parameters) and ``context.*`` (middleware
    context). Approval is only required when the condition evaluates to true.
    Entries in ``inputs`` define generated tools that collect required text
    and return it as their result. No Python implementation is needed.

    Example YAML:
        approval:
          tools:
            - order_tools.delete_order
            - order_tools.process_refund: param.amount > 50 and not context.is_admin
          inputs:
            - get_mfa:
                prompt: "Use this tool when authentication requires an MFA code."
                label: MFA code
                sensitive: true
                params:
                  - reason: str
                  - account_email: str
          timeout: 3600
          message: "This action requires human approval before proceeding."
    """
    tools: List[Union[str, Dict[str, str]]] = Field(
        default_factory=list,
        description="Tool names or one-key mappings to conditions requiring human approval before execution",
    )
    inputs: List[Dict[str, ApprovalInput]] = Field(
        default_factory=list,
        description="One-key mappings from tool names to human input configuration",
    )
    timeout: int = Field(default=3600, ge=30, le=604800, description="Seconds to wait for approval before timing out")
    message: Optional[str] = Field(default=None, description="Custom message shown to human approvers")
    on_rejection: Literal["fail", "continue"] = Field(default="fail", description='Behavior when rejected. "fail" terminates the run. "continue" resumes with a rejection message to the LLM.')

    @field_validator("tools")
    @classmethod
    def _validate_tools(cls, entries):
        for entry in entries:
            if isinstance(entry, dict) and len(entry) != 1:
                raise ValueError("approval tool entry must have exactly one key")
        return entries

    @field_validator("inputs")
    @classmethod
    def _validate_inputs(cls, entries):
        names = set()
        for entry in entries:
            if len(entry) != 1:
                raise ValueError("approval input entry must have exactly one key")
            name = next(iter(entry))
            if not name.isascii() or not name.isidentifier():
                raise ValueError("approval input names must be identifiers without dots")
            if len(name) > 64:
                raise ValueError("approval input tool names must be at most 64 characters")
            if name in {"search_tools", "use_tool"}:
                raise ValueError(f"Approval input name '{name}' is reserved for tool discovery")
            if name in names:
                raise ValueError(f"Duplicate approval input name: {name}")
            names.add(name)
        return entries

    @model_validator(mode="after")
    def _validate_distinct_entries(self):
        tool_refs = {entry if isinstance(entry, str) else next(iter(entry)) for entry in self.tools}
        input_refs = {next(iter(entry)) for entry in self.inputs}
        overlap = tool_refs & input_refs
        if overlap:
            raise ValueError(f"Names cannot appear in both approval.tools and approval.inputs: {', '.join(sorted(overlap))}")
        return self

    def tool_rules(self) -> dict[str, GuardrailRule]:
        """Expand legacy ref entries with their global review settings. The last entry wins."""
        rules = {}
        for entry in self.tools:
            ref, condition = (entry, None) if isinstance(entry, str) else next(iter(entry.items()))
            rules[ref] = GuardrailRule(
                mode="review", condition=condition, timeout=self.timeout, message=self.message, on_rejection=self.on_rejection,
            )
        return rules


OAUTH_APP_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"


def _validate_context_user(value: str, key: str) -> str:
    path = value.removeprefix("context.")
    if path == value or any(not part or part.startswith("_") for part in path.split(".")):
        raise ValueError(f"{key}.user must be a context.<path> expression such as context.user_id")
    return value


class McpCredentialConfig(BaseModel):
    """
    Per-user credential for an MCP server.

    connic sends the token stored for the end user named by ``user`` in the
    environment's user credential ``name`` as ``Authorization: Bearer``. Without
    a stored token the server is skipped for the run. With ``connect_tool`` the
    agent gets a ``connect_<server>`` tool that returns a connect link for that user.

    Example YAML:
        credential:
          name: sisense
          user: context.user_id
          connect_tool: true
    """
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., pattern=OAUTH_APP_NAME_PATTERN, description="Name of the environment's user credential")
    user: str = Field(..., description="context.<path> holding the end user's ID, set by middleware")
    connect_tool: bool = Field(
        default=False,
        description="Add a connect_<server> tool that returns a connect link when the user has no token",
    )

    @field_validator("user")
    @classmethod
    def _validate_user(cls, value: str) -> str:
        return _validate_context_user(value, "credential")


class McpOAuthConfig(BaseModel):
    """Deprecated: the former name of ``credential``, with ``app`` for ``name``."""
    model_config = ConfigDict(extra="forbid")

    app: str = Field(..., pattern=OAUTH_APP_NAME_PATTERN, description="Name of the environment's user credential")
    user: str = Field(..., description="context.<path> holding the end user's ID, set by middleware")
    connect_tool: bool = Field(default=False, description="Add a connect_<server> tool")

    @field_validator("user")
    @classmethod
    def _validate_user(cls, value: str) -> str:
        return _validate_context_user(value, "oauth")


class McpServerConfig(BaseModel):
    """
    Configuration for an MCP (Model Context Protocol) server connection.

    MCP servers provide external tools that agents can use. The connection
    is established from within the deployed agent container over Streamable HTTP.

    Example YAML:
        mcp_servers:
          - name: filesystem
            url: https://mcp.example.com/filesystem
            tools:
              - read_file
              - write_file
            headers:
              Authorization: "Bearer ${API_TOKEN}"
              X-User-Id: "${context.user_id}"

        # MCP server reachable only inside a private network, routed via a connic bridge:
          - name: internal-mcp
            url: http://mcp.internal:8080/mcp
            bridge: ${INTERNAL_BRIDGE_ID}

        # Per-user server, attached only when middleware set a token:
          - name: analytics
            url: https://analytics.example.com/mcp
            headers:
              Authorization: "Bearer ${context.analytics_token}"
            condition: context.analytics_token != null
            optional: true

        # Per-user OAuth sign-in or API token through an environment user credential:
          - name: sisense
            url: https://sisense.example.com/mcp
            credential:
              name: sisense
              user: context.user_id
    """
    name: str = Field(..., description="Unique identifier for this MCP server connection")
    url: str = Field(..., description="URL of the MCP server endpoint")
    tools: Optional[List[str]] = Field(
        default=None,
        description="Optional list of tool names to include. If omitted, all tools from the server are available."
    )
    headers: Optional[Dict[str, str]] = Field(
        default=None,
        description=(
            "Optional HTTP headers for authentication. Supports ${VAR} environment "
            "substitution and ${context.*} per-run context substitution."
        )
    )
    discoverable: bool = Field(
        default=False,
        description="When true, tools from this MCP server are indexed for on-demand discovery via search_tools instead of being loaded into the LLM context upfront."
    )
    bridge: Optional[str] = Field(
        default=None,
        description=(
            "Optional connic bridge ID. When set, the MCP server's URL is "
            "tunneled through that bridge so private/on-prem MCP servers can be "
            "reached without exposing them publicly. Supports ${VAR} substitution."
        ),
    )
    condition: Optional[str] = Field(
        default=None,
        description=(
            "Optional expression evaluated per run with the same grammar as conditional tools. "
            "The server is only connected when it evaluates to true."
        ),
    )
    optional: bool = Field(
        default=False,
        description=(
            "When true, a failure to connect or list tools skips this server for the run "
            "instead of failing the run. The failure is recorded in context['mcp_errors']."
        ),
    )
    credential: Optional[McpCredentialConfig] = Field(
        default=None,
        description="Per-user credential: send the end user's stored token from an environment user credential.",
    )
    oauth: Optional[McpOAuthConfig] = Field(
        default=None,
        description="Deprecated: use credential, with name instead of app.",
    )

    @field_validator("condition")
    @classmethod
    def _validate_condition(cls, condition: Optional[str]) -> Optional[str]:
        if condition is not None:
            try:
                ast.parse(condition, mode="eval")
            except SyntaxError as e:
                raise ValueError(f"Invalid condition syntax '{condition}': {e}") from e
        return condition

    @model_validator(mode="after")
    def _validate_credential(self):
        if self.oauth:
            translated = McpCredentialConfig(name=self.oauth.app, user=self.oauth.user, connect_tool=self.oauth.connect_tool)
            if self.credential and self.credential != translated:
                raise ValueError(f"MCP server '{self.name}' sets both credential and the deprecated oauth; keep credential")
            self.credential = translated
        if self.credential and any(key.lower() == "authorization" for key in self.headers or {}):
            raise ValueError(f"MCP server '{self.name}' cannot set an Authorization header together with credential")
        return self


class AgentAppConfig(BaseModel):
    """
    An app in apps/ whose instances the agent can use according to access.apps.

    Example YAML:
        apps:
          - app: reports
            condition: context.user.role != null
            max_age_days: 90
            user: context.user
    """
    model_config = ConfigDict(extra="forbid")

    app: str = Field(..., description="Key of the app, the name of its apps/<key>.yaml file")
    condition: Optional[str] = Field(
        default=None,
        description=(
            "Optional expression evaluated per run with the same grammar as conditional tools. "
            "The agent's instance tools only offer this app when the condition is true."
        ),
    )
    max_age_days: Optional[int] = Field(
        default=None,
        ge=1,
        description="Days after which the instances this agent publishes are deleted. Omit to keep them until deleted.",
    )
    user: Optional[str] = Field(
        default=None,
        description=(
            "context.<path> holding the end user: an ID, or an object with id and optionally email, name and groups. "
            "app_publish and app_restore then return an embed link signed in as that user."
        ),
    )

    @field_validator("app")
    @classmethod
    def _validate_app(cls, value: str) -> str:
        if not APP_KEY_PATTERN.fullmatch(value):
            raise ValueError(f"apps: '{value}' isn't an app key")
        return value

    @field_validator("condition")
    @classmethod
    def _validate_condition(cls, condition: Optional[str]) -> Optional[str]:
        if condition is not None:
            try:
                ast.parse(condition, mode="eval")
            except SyntaxError as e:
                raise ValueError(f"Invalid condition syntax '{condition}': {e}") from e
        return condition

    @field_validator("user")
    @classmethod
    def _validate_user(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        path = value.removeprefix("context.")
        if path == value or any(not part or part.startswith("_") for part in path.split(".")):
            raise ValueError("apps[].user must be a context.<path> expression such as context.user")
        return value


PASSKEY_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"


class BrowserConfig(BaseModel):
    """
    Browser tool configuration.

    Passkeys are created under Settings → User Credentials & Passkeys. Each page of the
    run's browser signs in with them on their domain.

    Example YAML:
        browser:
          passkeys:
            - insurer
    """
    model_config = ConfigDict(extra="forbid")

    passkeys: List[str] = Field(
        default_factory=list,
        max_length=10,
        description="Names of the environment's passkeys that the browser signs in with",
    )

    @field_validator("passkeys")
    @classmethod
    def _validate_passkeys(cls, value: List[str]) -> List[str]:
        for name in value:
            if not re.fullmatch(PASSKEY_NAME_PATTERN, name):
                raise ValueError(f"Invalid passkey name '{name}'. Use 1-64 lowercase letters, digits, hyphens, or underscores.")
        if len(set(value)) != len(value):
            raise ValueError("browser.passkeys lists a passkey more than once")
        return value


class Tool(BaseModel):
    """
    Represents a tool that an agent can use.
    In the SDK, this wraps a Python function.
    
    For predefined tools (is_predefined=True), the func may be None
    and will be injected by the runner at build time.
    """
    name: str
    description: str = ""
    func: Optional[Callable[..., Any]] = None  # None for predefined tools until injection
    is_async: bool = False
    
    # JSON Schema for LLM function calling
    parameters: Dict[str, Any] = Field(default_factory=dict)
    
    # True for tools that will be injected by runner (trigger_agent, retrieval_query, etc.)
    is_predefined: bool = False
    
    # Condition expression for conditional tool availability (evaluated per-request)
    condition: Optional[str] = None

    # Canonical tool reference (e.g. calculator.add or billing.calculator.add)
    ref: Optional[str] = None

    class Config:
        arbitrary_types_allowed = True
    
    async def execute(self, **kwargs) -> Any:
        """Execute the tool, handling both sync and async functions."""
        if self.func is None:
            raise ValueError(f"Tool '{self.name}' has no function. Predefined tools must be injected by runner.")
        if self.is_async:
            return await self.func(**kwargs)
        else:
            # Run sync function in thread pool to not block event loop
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, lambda: self.func(**kwargs))
    
    def execute_sync(self, **kwargs) -> Any:
        """Execute the tool synchronously."""
        if self.func is None:
            raise ValueError(f"Tool '{self.name}' has no function. Predefined tools must be injected by runner.")
        if self.is_async:
            return asyncio.run(self.func(**kwargs))
        return self.func(**kwargs)


class AgentConfig(BaseModel):
    """Configuration for an Agent as defined in YAML."""
    # Required fields
    version: str = Field(..., description="Configuration schema version. Currently only '1.0' is supported.")
    name: str = Field(..., description="Unique identifier for the agent")
    description: str = Field(..., description="Human-readable description of what the agent does")
    
    # Agent type - determines execution mode
    type: AgentType = Field(default=AgentType.LLM, description="Agent execution type")
    
    # LLM agent fields (required when type=llm)
    model: Optional[Union[str, List[Union[str, Dict[str, str]]]]] = Field(
        default=None,
        description="The AI model to use (required for LLM agents). A list is checked before every model call: "
                    "the first {model: condition} entry whose condition is true is used, else the last entry, "
                    "a model name without a condition.",
    )
    voice_config: Optional[VoiceConfig] = Field(
        default=None,
        description="Native realtime voice settings. Uses the agent's model, prompt, and tools.",
    )
    fallback_model: Optional[str] = Field(default=None, description="Fallback AI model to use after a failed primary request (LLM agents only)")
    system_prompt: Optional[str] = Field(default=None, description="Instructions that define the agent's behavior")
    temperature: float = Field(default=1.0, ge=0.0, le=2.0, description="Controls randomness in output")
    tools: List[Any] = Field(default_factory=list, description="List of tools the agent can use. Each is a string (always available) or a mapping {tool_ref: condition_expression}. Tool refs must use the exact module path under tools/, such as module.function or directory.module.function. Tools of a connector are connector:<key>.<tool>, such as connector:support-bot.get_chat, or connector:<key>.* for all of them; the model sees them as <key>__<tool>.")
    discoverable_tools: List[Any] = Field(default_factory=list, description="Tools indexed for on-demand discovery via search_tools. Same syntax as tools, including connector:<key>.<tool>. These are not loaded into the LLM context upfront; the agent finds them by calling search_tools with a natural language query.")
    tool_search: ToolSearchConfig | None = None

    steps: List[JsonValue] = Field(default_factory=list, description="Workflow steps, including conditional agents, choose and stop")
    agents: List[str] = Field(default_factory=list, description="Child agent names in dispatch order. Derived from steps for workflows.")
    
    # Tool agent fields (required when type=tool)
    tool_name: Optional[str] = Field(default=None, description="Tool to execute for tool-type agents using the exact module path under tools/ (module.function or directory.module.function)")
    
    access: Optional[AgentAccess] = Field(
        default=None,
        description="Access rules of the database, file and Retrieval tools, in the format apps use. "
                    "Anything without a rule is denied. If omitted, these tools have unrestricted access.",
    )
    lookups: Optional[Dict[str, AppLookup]] = Field(
        default=None, description="Documents, or lists of values, resolved for access rules by name.",
    )

    # Deprecated: replaced by access, which connic builds from them while they still work.
    database: Optional[DatabaseAccessConfig] = Field(
        default=None,
        description="Deprecated, use access. Access control configuration for database tools. "
                    "If omitted, the agent has unrestricted database access."
    )
    retrieval: Optional[RetrievalAccessConfig] = Field(
        default=None,
        validation_alias=AliasChoices("retrieval", "knowledge"),
        description="Deprecated, use access. Access control configuration for retrieval tools. "
                    "If omitted, the agent has unrestricted retrieval access."
    )
    files: Optional[FilesAccessConfig] = Field(
        default=None,
        description="Deprecated, use access. Access control configuration for file tools. "
                    "If omitted, the agent has unrestricted file access."
    )

    # MCP server connections
    mcp_servers: List[McpServerConfig] = Field(
        default_factory=list,
        description="List of MCP servers to connect to for external tools (max: 50 per agent)",
    )

    browser: Optional[BrowserConfig] = Field(
        default=None,
        description="Browser tool configuration, such as the passkeys the browser signs in with.",
    )

    apps: List[AgentAppConfig] = Field(
        default_factory=list,
        description="Apps available to this agent. access.apps controls which instance tools the agent can use.",
    )

    # Output schema for structured output (LLM agents only)
    output_schema: Optional[str] = Field(
        default=None, 
        description="Name of the output schema file (without .json extension) from schemas/ directory. LLM agents only."
    )
    
    # Runtime field - populated by loader, not from YAML
    output_schema_dict: Optional[Dict[str, Any]] = Field(
        default=None,
        description="The loaded JSON Schema dict (populated at runtime by loader)"
    )
    source_path: Optional[str] = Field(
        default=None,
        description="The relative path to the agent YAML file (populated at runtime by loader)"
    )

    # A/B test fields - populated by loader, not from YAML
    is_test_variant: bool = Field(
        default=False,
        description="True if this agent is a test variant (name matches {base}-test-{name} pattern)"
    )
    base_agent_name: Optional[str] = Field(
        default=None,
        description="Name of the base agent this is a test variant of (populated at runtime by loader)"
    )
    test_name: Optional[str] = Field(
        default=None,
        description="Test identifier extracted from the agent name (part after -test-). Populated at runtime by loader."
    )
    
    # Reasoning configuration (LLM agents only)
    reasoning_effort: Optional[str] = Field(
        default=None,
        description="How hard the model should think. `auto` (default) uses the provider's own default; `off` disables reasoning where the model allows it; `minimal`/`low`/`medium`/`high`/`xhigh` map to the provider's effort levels. Captured reasoning is always shown in run traces when the provider returns it."
    )
    reasoning_budget: Optional[int] = Field(
        default=None, ge=1,
        description="Deprecated. Explicit token budget for reasoning, supported only by legacy models that accept a raw budget (e.g. Anthropic Claude 3.7/Sonnet 4, Gemini 2.5). Current-generation models reject this parameter; use `reasoning_effort` instead."
    )

    # Deprecated — kept for one minor version to ease migration. Use reasoning_effort instead.
    reasoning: Optional[bool] = Field(
        default=None,
        description="Deprecated. Use `reasoning_effort` ('auto' or 'off') instead."
    )
    
    # Common optional fields
    max_concurrent_runs: int = Field(default=1, ge=1, description="Maximum simultaneous runs allowed")
    retry_options: Optional[RetryOptions] = Field(
        default=None,
        description="Retry configuration for model requests, tool reflection, and non-LLM operations",
    )
    timeout: Optional[int] = Field(default=None, ge=5, description="Max execution time in seconds (min: 5). Capped by subscription.")
    max_iterations: int = Field(
        default=100, ge=1,
        description="Maximum number of agent loop iterations per run. Each iteration is one LLM call (e.g. agent output, tool call, next output). Prevents infinite loops and excessive resource consumption."
    )
    concurrency: Optional[ConcurrencyConfig] = Field(default=None, description="Key-based concurrency control. Ensures only one run per unique key value at a time.")
    
    # Persistent session configuration
    session: Optional[Union[SessionConfig, StrictBool]] = Field(
        default=None,
        description="Persistent session configuration. True shares one session across all runs "
                    "of this agent. Use an object to configure the key, TTL, history, and browser persistence."
    )

    # Context compression configuration
    context_compression: Optional[ContextCompressionConfig] = Field(
        default=None,
        description="Context compression configuration for long-running LLM sessions.",
    )

    prompt_cache: Optional[PromptCacheConfig] = Field(
        default=None,
        description="Reusable prefix and requested cache duration for text model calls.",
    )

    sandbox: Optional[SandboxConfig] = Field(
        default=None,
        description="Sandbox configuration. Adds the run_code tool, which runs Python code; "
                    "with tool_code_mode, the code calls the agent's tools.",
    )
    
    # Guardrails configuration
    guardrails: Optional[GuardrailsConfig] = Field(
        default=None,
        description="Rules for agent input, output and individual tool calls."
    )

    # Human-in-the-loop approval configuration
    approval: Optional[ApprovalConfig] = Field(
        default=None,
        description="Human-in-the-loop approval configuration. "
                    "Specifies which tools require human approval before execution."
    )

    @field_validator('session')
    @classmethod
    def normalize_session(cls, value) -> Optional[SessionConfig]:
        if value is True:
            return SessionConfig()
        if value is False:
            return None
        return value
    
    @field_validator('version')
    @classmethod
    def validate_version(cls, v: str) -> str:
        if v != "1.0":
            raise ValueError(f"Unsupported version '{v}'. Currently only '1.0' is supported.")
        return v
    
    @field_validator('name')
    @classmethod
    def validate_name(cls, v: str) -> str:
        import re
        if not re.match(r'^[a-z0-9][a-z0-9-]*[a-z0-9]$|^[a-z0-9]$', v):
            raise ValueError(
                f"Invalid agent name '{v}'. Use lowercase letters, numbers, and hyphens. "
                "Must start and end with a letter or number."
            )
        return v

    @field_validator('model')
    @classmethod
    def validate_model_list(cls, v):
        if not isinstance(v, list):
            return v
        if not v or not isinstance(v[-1], str):
            raise ValueError("A model list ends with the default model, a model name without a condition")
        for entry in v[:-1]:
            if not isinstance(entry, dict) or len(entry) != 1:
                raise ValueError("Every model in a list but the last needs a condition: {model: condition}")
            model, condition = next(iter(entry.items()))
            try:
                ast.parse(condition, mode="eval")
            except SyntaxError as e:
                raise ValueError(f"Invalid condition syntax '{condition}' for model '{model}': {e}") from e
        return v

    @field_validator('mcp_servers')
    @classmethod
    def validate_mcp_servers_limit(cls, v: List[McpServerConfig]) -> List[McpServerConfig]:
        """Validate MCP servers limit (max 50 per agent)."""
        if len(v) > 50:
            raise ValueError(
                f"Too many MCP servers: {len(v)} configured (max: 50 per agent). "
                "Consider consolidating servers or removing unused ones."
            )
        return v
    
    @model_validator(mode='after')
    def _migrate_legacy_reasoning_fields(self):
        if self.reasoning_budget is not None:
            import warnings
            warnings.warn(
                "AgentConfig.reasoning_budget is deprecated and only works with legacy models; "
                "use reasoning_effort instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        # Translate the legacy `reasoning: bool` flag into the new
        # `reasoning_effort` enum so the rest of the pipeline only reads one field.
        if self.reasoning is not None and self.reasoning_effort is None:
            import warnings
            warnings.warn(
                "AgentConfig.reasoning is deprecated; use reasoning_effort "
                "('auto' or 'off') instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            self.reasoning_effort = "off" if self.reasoning is False else "auto"
        self.reasoning = None
        return self

    @field_validator('apps')
    @classmethod
    def validate_apps(cls, v: List[AgentAppConfig]) -> List[AgentAppConfig]:
        seen = set()
        for entry in v:
            if entry.app in seen:
                raise ValueError(f"apps: app '{entry.app}' is listed twice")
            seen.add(entry.app)
        return v

    @model_validator(mode='after')
    def validate_files_session_only(self):
        files = self.files
        if files and not self.session and (
            files.session_only or any(p.session_only for p in (files.folders or {}).values())
        ):
            raise ValueError("files.session_only requires session to be configured")
        return self

    @model_validator(mode='after')
    def validate_access(self):
        if self.access is not None and self.uses_legacy_access():
            raise ValueError("Use access or the deprecated database, retrieval and files, not both")
        if self.lookups is not None and self.access is None:
            raise ValueError("lookups need access")
        lookups = self.lookups or {}
        reserved = _RESERVED_LOOKUP_NAMES | AGENT_NAMES
        if self.access and self.access.apps is not None:
            reserved = reserved | {"instance"}
            declared = {entry.app for entry in self.apps}
            for key in self.access.apps:
                if key != "*" and key not in declared:
                    raise ValueError(f"access.apps.{key}: declare '{key}' under apps")
        check_lookups(lookups, AGENT_NAMES, reserved)
        if self.access is not None:
            self.access.check_rules(set(lookups))
        return self

    def uses_legacy_access(self) -> bool:
        return any(getattr(self, field) is not None for field in ("database", "retrieval", "files"))

    def access_rules(self) -> Optional[Dict[str, Any]]:
        """The agent's access rules as connic enforces them; None when its tools have unrestricted access.

        The deprecated database, retrieval and files settings become the same rules.
        """
        if self.access is not None:
            return self.access.model_dump(exclude_none=True)
        if not self.uses_legacy_access():
            return None
        return {
            "database": _legacy_scopes(self.database, "collections", _legacy_database_rules),
            "files": _legacy_scopes(self.files, "folders", _legacy_file_rules),
            "retrieval": _legacy_scopes(self.retrieval, "namespaces", _legacy_retrieval_rules),
        }

    @model_validator(mode='after')
    def normalize_reviews(self):
        if self.approval and self.approval.tools:
            if self.guardrails is None:
                self.guardrails = GuardrailsConfig()
            for ref, rule in self.approval.tool_rules().items():
                rules = self.guardrails.tools.setdefault(ref, [])
                if rule not in rules:
                    rules.append(rule)
            self.guardrails.validate_rules()
        if self.guardrails:
            if self.approval is None and any(rule.requires_review for _, rule in self.guardrails.rules()):
                self.approval = ApprovalConfig()
            if self.approval and any(ref in self.guardrails.tools for item in self.approval.inputs for ref in item):
                raise ValueError("Names cannot appear in both guardrails.tools and approval.inputs")
        return self

    @model_validator(mode='after')
    def validate_type_requirements(self):
        """Validate that required fields are present based on agent type."""
        if self.steps and self.type != AgentType.WORKFLOW:
            raise ValueError("steps requires type: workflow")
        if self.guardrails and any(rule.on_rejection == "rewrite" for rule in self.guardrails.output):
            if not self.model or any(model == DECISION_MODEL for model, _ in model_choices(self.model)):
                raise ValueError("Output rewrites require a generative model")
        if self.approval and self.approval.inputs and self.type != AgentType.LLM:
            raise ValueError("approval.inputs is only supported for LLM agents")
        if self.voice_config is not None and self.type != AgentType.LLM:
            raise ValueError("voice_config is only supported for LLM agents")
        if self.apps and self.type != AgentType.LLM:
            raise ValueError("apps is only supported for LLM agents")
        if self.sandbox is not None and self.type != AgentType.LLM:
            raise ValueError("sandbox is only supported for LLM agents")
        if self.sandbox is not None and self.sandbox.tool_code_mode and self.voice_config is not None:
            raise ValueError("sandbox.tool_code_mode is not supported for voice agents")
        if self.prompt_cache is not None:
            if self.type != AgentType.LLM:
                raise ValueError("prompt_cache is only supported for LLM agents")
            if self.voice_config is not None:
                raise ValueError("prompt_cache is not supported for voice agents")
            for model, _ in model_choices(self.model) + model_choices(self.fallback_model):
                self.prompt_cache.validate_model(model)
        if self.type == AgentType.LLM:
            if not self.model:
                raise ValueError("LLM agents require 'model' to be specified")
            if not self.system_prompt:
                raise ValueError("LLM agents require 'system_prompt' to be specified")
            if self.voice_config is not None:
                if isinstance(self.model, list):
                    raise ValueError("Voice agents take one model, not a list")
                resolve_voice_model(self.model)
                if self.guardrails and self.guardrails.input:
                    raise ValueError("Input guardrails are not supported for voice agents because audio is streamed immediately")
                if self.guardrails and self.guardrails.output:
                    raise ValueError("Output guardrails are not supported for voice agents because speech is streamed immediately")
                for field in ("approval", "output_schema", "output_schema_dict", "fallback_model"):
                    if getattr(self, field) is not None:
                        raise ValueError(f"{field} is not supported for voice agents")
                if self.context_compression is not None:
                    # The voice provider compresses the call itself; only these two settings apply.
                    for field in self.context_compression.model_fields_set - {"enabled", "max_prompt_tokens"}:
                        raise ValueError(f"context_compression.{field} is not supported for voice agents")
                listed = {next(iter(entry), None) if isinstance(entry, dict) else entry for entry in self.tools}
                for key, tool_ref in (self.voice_config.keypad or {}).items():
                    if tool_ref not in listed:
                        raise ValueError(f"voice_config.keypad key '{key}' must reference a tool listed in tools")
        elif self.type in (AgentType.WORKFLOW, AgentType.SEQUENTIAL):
            if self.context_compression:
                raise ValueError("context_compression is only supported for LLM agents")
            if self.type == AgentType.WORKFLOW:
                if not self.steps:
                    raise ValueError("Workflow agents require a non-empty 'steps' list")
                names = workflow_agents(self.steps)
                if self.agents and self.agents != names:
                    raise ValueError("Workflow agents use 'steps' instead of 'agents'")
                self.agents = names
            elif not self.agents:
                raise ValueError("Sequential agents require 'agents' list to be defined")
        elif self.type == AgentType.TOOL:
            if self.context_compression:
                raise ValueError("context_compression is only supported for LLM agents")
            if not self.tool_name:
                raise ValueError("Tool agents require 'tool_name' to be specified")
        return self


class Agent(BaseModel):
    """
    The runtime representation of an Agent.
    """
    config: AgentConfig
    tools: List[Tool] = Field(default_factory=list)
    discoverable_tools: List[Tool] = Field(default_factory=list)
    
    def get_tool(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        for tool in self.tools:
            if tool.name == name:
                return tool
        return None
    
    def get_tools_schema(self) -> List[Dict[str, Any]]:
        """Get the JSON schema for all tools, formatted for LLM function calling."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            }
            for tool in self.tools
        ]
