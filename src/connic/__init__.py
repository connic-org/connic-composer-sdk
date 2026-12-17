"""
connic composer SDK - Build agents with code.

This SDK allows you to define AI agents using YAML configuration files
and extend them with custom Python tools.

Basic usage:
    from connic import Agent, Tool, ProjectLoader
    
    loader = ProjectLoader("./my-project")
    agents = loader.load_agents()

Middleware:
    The 'before' middleware receives a dict representing the user message,
    allowing you to attach documents, images, or modify the content.
    
    from connic import StopProcessing
    
    async def before(content: dict, context: dict) -> dict:
        # content = {"role": "user", "parts": [...]}
        # Each part is either {"text": "..."} or {"data": bytes, "mime_type": "..."}
        pdf = open("doc.pdf", "rb").read()
        content["parts"].append({"data": pdf, "mime_type": "application/pdf"})
        return content
    
    async def after(response: str, context: dict) -> str:
        return response

    async def cleanup(run: dict, context: dict) -> None:
        # Runs once the run has ended: completed, failed, timed out or cancelled
        pass
"""

# Predefined tools module - for use in custom tools
from . import tools
from .bridge import bridge_host
from .core import (
    AbortTool,
    Agent,
    AgentConfig,
    ApprovalConfig,
    ApprovalInput,
    ContextCompressionConfig,
    GuardrailResult,
    Middleware,
    ReplaceParams,
    RetryOptions,
    SessionHistoryCompactionConfig,
    StopProcessing,
    Tool,
    ToolFile,
    ToolHook,
    TransferCall,
    VoiceConfig,
    VoiceInterruptionConfig,
    VoiceTurnDetectionConfig,
)
from .decisions import DecisionAnswer, DecisionAnswers, decide
from .loader import ProjectLoader

__version__ = "0.1.77"

__all__ = [
    "AbortTool",
    "Agent",
    "AgentConfig",
    "ApprovalConfig",
    "ApprovalInput",
    "ContextCompressionConfig",
    "SessionHistoryCompactionConfig",
    "Tool",
    "ToolFile",
    "ToolHook",
    "TransferCall",
    "VoiceConfig",
    "VoiceInterruptionConfig",
    "VoiceTurnDetectionConfig",
    "RetryOptions",
    "Middleware",
    "ReplaceParams",
    "StopProcessing",
    "GuardrailResult",
    "DecisionAnswer",
    "DecisionAnswers",
    "decide",
    "ProjectLoader",
    "bridge_host",
    "tools",
    "__version__",
]
