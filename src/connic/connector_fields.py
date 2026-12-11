"""Config fields of connectors declared in code.

Mirrors connic's connector schemas for the settings a ``connectors/<key>.yaml``
file can declare; a backend test keeps the two in sync. Each field has a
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

_VARIABLE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_INTEGER = re.compile(r"-?[0-9]+")

# Voice numbers answer calls with the agent of their trigger and place calls for the agents under calls.
_VOICE_FIELDS = {
    "to": {"type": "text", "level": "call"},
    "ring_seconds": {"type": "number", "default": 30, "min": 5, "max": 120, "level": "call"},
    "transfer_numbers": {"type": "textarea"},
    "allowed_callers": {"type": "textarea", "level": "trigger"},
    "fallback_number": {"type": "text", "level": "trigger"},
    "max_wait_seconds": {"type": "number", "default": 30, "min": 0, "max": 900, "level": "trigger"},
    "hold_audio_path": {"type": "text", "level": "trigger"},
}

# WhatsApp numbers the business also uses in the WhatsApp Business app: "all" adds its replies as runs.
_WHATSAPP_EVENT_TYPES = {"type": "select", "default": "messages", "options": ["messages", "all"], "level": "trigger"}

# connectors/*.yaml groups the rate limit fields under one ``rate_limit`` block.
RATE_LIMIT_BLOCK = {
    "total": "rate_limit_per_minute",
    "per_ip": "rate_limit_per_ip_per_minute",
    "key": "rate_limit_key",
    "per_key": "rate_limit_per_key_per_minute",
}
_RATE_LIMIT_LABELS = {name: f"rate_limit.{key}" for key, name in RATE_LIMIT_BLOCK.items()}


def _rate_limits() -> Dict[str, Dict[str, Any]]:
    limit = {"type": "number", "default": 0, "min": 0, "max": 1000}
    return {
        "rate_limit_per_minute": limit,
        "rate_limit_per_ip_per_minute": limit,
        "rate_limit_key": {"type": "text"},
        "rate_limit_per_key_per_minute": limit,
    }


CONFIG_FIELDS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "http": {
        "outbound_url": {"type": "url", "required_for": ["results"]},
        "require_auth": {"type": "boolean", "default": True},
        "http_status_field": {"type": "text"},
        **_rate_limits(),
        "sync": {"type": "boolean", "default": False},
    },
    "cron": {
        # The dashboard suggests a daily schedule; a file sets its own.
        "schedule": {"type": "cron", "required": True},
        "timezone": {"type": "timezone", "default": "UTC"},
        "prompt": {"type": "textarea"},
    },
    "kafka": {
        "topic": {"type": "text", "required": True},
        "group_id": {"type": "text"},
        "auto_offset_reset": {"type": "select", "default": "latest", "options": ["latest", "earliest"]},
    },
    "websocket": {
        "streaming": {"type": "boolean", "default": True},
        "progress_events": {"type": "boolean", "default": False, "show_when": {"streaming": [True]}},
        "require_auth": {"type": "boolean", "default": True},
        "session_timeout": {"type": "number", "default": 3600, "min": 60, "max": 86400},
        "max_messages_per_session": {"type": "number", "default": 100, "min": 1, "max": 10000},
        **_rate_limits(),
    },
    "mcp": {
        "require_auth": {"type": "boolean", "default": True},
        "error_status_field": {"type": "text"},
        **_rate_limits(),
        "sync": {"type": "boolean", "default": True},
    },
    "sqs": {
        "queue_url": {"type": "url", "required": True},
        "max_messages": {"type": "number", "default": 10, "min": 1, "max": 10},
        "wait_time_seconds": {"type": "number", "default": 20, "min": 0, "max": 20},
        "visibility_timeout": {"type": "number", "default": 300, "min": 6, "max": 43200},
        "message_group_id": {"type": "text", "level": "result"},
    },
    "s3": {
        "bucket_name": {"type": "text", "required": True},
        "region": {"type": "text"},
        "prefix": {"type": "text", "level": "trigger"},
        "suffix": {"type": "text", "level": "trigger"},
        "event_types": {"type": "select", "default": "created", "options": ["created", "all"], "level": "trigger"},
        "include_content": {"type": "boolean", "default": False},
        "max_file_size_mb": {"type": "number", "default": 10, "min": 1, "max": 32},
    },
    "postgres": {
        "channel": {"type": "text", "required_for": ["triggers"]},
        "parse_json_payload": {"type": "boolean", "default": True},
    },
    "email": {
        "mailbox": {"type": "text", "default": "INBOX"},
        "mark_as_read": {"type": "boolean", "default": True},
        "filter_unread_only": {"type": "boolean", "default": True, "level": "trigger"},
        "filter_from": {"type": "text", "level": "trigger"},
        "filter_subject": {"type": "text", "level": "trigger"},
        "from_address": {"type": "text", "required_for": ["results"]},
        "from_name": {"type": "text"},
        "default_to": {"type": "text", "level": "result"},
    },
    "stripe": {
        "webhook_secret": {"type": "password", "sensitive": True},
    },
    "telegram": {
        "allowed_user_ids": {"type": "textarea", "level": "trigger"},
        "chat_id": {"type": "text", "accepts_integer": True, "level": "result"},
    },
    "slack": {
        "channel_id": {"type": "text", "level": "result"},
    },
    "github": {
        "repository": {"type": "text", "required": True},
        "events": {"type": "textarea", "required": True, "default": "issues.opened", "level": "trigger"},
    },
    "twilio": {
        "phone_number": {"type": "text", "required": True},
        **_VOICE_FIELDS,
    },
    "twilio_messaging": {
        "channel": {"type": "select", "required": True, "default": "sms", "options": ["sms", "whatsapp", "rcs"]},
        "sender": {"type": "text", "required": True},
        "to": {"type": "text", "level": "result"},
        "messaging_service_sid": {"type": "text", "level": "result"},
        "content_sid": {"type": "text", "level": "result"},
        "content_variables": {"type": "textarea", "level": "result"},
    },
    "telnyx": {
        "phone_number": {"type": "text", "required": True},
        "outbound_voice_profile_id": {"type": "text", "required_for": ["calls"]},
        **_VOICE_FIELDS,
    },
    "sip": {
        "setup": {"type": "select", "required": True, "default": "register", "options": ["register", "trunk"]},
        "server": {"type": "text"},
        "port": {"type": "number", "min": 1, "max": 65535},
        "transport": {"type": "select", "required": True, "default": "tls", "options": ["tls", "tcp", "udp"]},
        "username": {"type": "text", "required": True, "show_when": {"setup": ["register"]}},
        "password": {"type": "password", "required": True, "sensitive": True, "show_when": {"setup": ["register"]}},
        "auth_username": {"type": "text", "show_when": {"setup": ["register"]}},
        "caller_id": {"type": "text"},
        "media_encryption": {"type": "select", "required": True, "default": "srtp", "options": ["srtp", "none"]},
        "codecs": {"type": "select", "required": True, "default": "g722,alaw,ulaw", "options": ["g722,alaw,ulaw", "alaw,ulaw"]},
        **_VOICE_FIELDS,
    },
    "telnyx_messaging": {
        "channel": {"type": "select", "required": True, "default": "sms", "options": ["sms", "whatsapp", "rcs"]},
        "sender": {"type": "text", "required": True},
        "whatsapp_profile_id": {"type": "text", "show_when": {"channel": ["whatsapp"]}},
        "event_types": {**_WHATSAPP_EVENT_TYPES, "show_when": {"channel": ["whatsapp"]}},
        "to": {"type": "text", "level": "result"},
        "whatsapp_template": {"type": "textarea", "show_when": {"channel": ["whatsapp"]}, "level": "result"},
    },
    "outlook": {
        "mailbox": {"type": "text", "required": True},
        "folder": {"type": "text", "default": "Inbox"},
        "mark_as_read": {"type": "boolean", "default": True},
        "default_to": {"type": "text", "level": "result"},
    },
    "rabbitmq": {
        "queue": {"type": "text", "required_for": ["triggers"]},
        "prefetch": {"type": "number", "default": 10, "min": 1, "max": 1000},
        "exchange": {"type": "text"},
        "routing_key": {"type": "text", "level": "result"},
    },
    "mqtt": {
        "topic_filter": {"type": "text", "required_for": ["triggers"]},
        "topic": {"type": "text", "required": True, "level": "result"},
        "qos": {"type": "number", "default": 1, "min": 0, "max": 1},
        "retain": {"type": "boolean", "default": False, "level": "result"},
        "client_id": {"type": "text"},
        "message_id_field": {"type": "text"},
    },
    "azure_service_bus": {
        "entity_type": {"type": "select", "default": "queue", "options": ["queue", "topic"]},
        "queue": {"type": "text", "required": True, "show_when": {"entity_type": ["queue"]}},
        "topic": {"type": "text", "required": True, "show_when": {"entity_type": ["topic"]}},
        "subscription": {"type": "text", "required_for": ["triggers"], "show_when": {"entity_type": ["topic"]}},
    },
    "jira": {
        "events": {"type": "textarea", "required": True, "default": "jira:issue_created", "level": "trigger"},
        "jql": {"type": "text", "required": True, "level": "trigger"},
        "project_key": {"type": "text", "required": True, "level": "result"},
        "issue_type": {"type": "text", "required": True, "default": "Task", "level": "result"},
    },
    "linear": {
        "team": {"type": "text", "required": True},
        "events": {"type": "textarea", "required": True, "default": "Issue.create\nComment.create", "level": "trigger"},
    },
    "notion": {
        "events": {"type": "textarea", "required": True, "default": "page.created\ncomment.created", "level": "trigger"},
        "data_source": {"type": "text"},
    },
    "gitlab": {
        # Results reply on the item that started the run, so only triggers need the project.
        "project": {"type": "text", "required_for": ["triggers"]},
        "events": {"type": "textarea", "required": True, "default": "issues.open\nnotes.create", "level": "trigger"},
    },
    "shopify": {
        "topics": {"type": "textarea", "required": True, "default": "ORDERS_CREATE\nORDERS_PAID", "level": "trigger"},
    },
    "pipedrive": {
        "record_type": {
            "type": "select", "required": True, "default": "deal",
            "options": ["deal", "lead", "person", "organization", "activity", "note"], "level": "trigger",
        },
        "action": {
            "type": "select", "required": True, "default": "create", "options": ["create", "change", "delete", "any"],
            "level": "trigger",
        },
        "ignore_api_changes": {"type": "boolean", "default": True, "level": "trigger"},
    },
    "teams": {
        "channel": {"type": "text", "level": "result"},
    },
    "gmail": {
        "mailbox": {"type": "text", "required": True},
        "label": {"type": "text", "default": "INBOX"},
        "mark_as_read": {"type": "boolean", "default": True},
        "default_to": {"type": "text", "level": "result"},
    },
    "google_sheets": {
        "spreadsheet": {"type": "text", "required": True},
        "sheet": {"type": "text"},
        "act_as": {"type": "text"},
    },
    "google_pubsub": {
        "push_service_account": {"type": "text", "required_for": ["triggers"]},
        "audience": {"type": "text"},
        "topic": {"type": "text", "required": True, "level": "result"},
    },
    "whatsapp": {
        "phone_number_id": {"type": "text", "required": True},
        "event_types": _WHATSAPP_EVENT_TYPES,
        "to": {"type": "text", "level": "result"},
    },
    "instagram": {
        "account": {"type": "text", "required": True},
    },
    "connic": {
        "events": {
            "type": "textarea", "required": True, "default": "run_finished",
            "options": [
                "run_finished", "build_failed", "deployment_succeeded", "agent_runs_failing", "judge_score_low",
                "budget_alert_triggered", "budget_limit_triggered", "cost_anomaly_detected", "managed_model_sunset",
                "managed_model_redirected",
            ],
            "level": "trigger",
        },
        "statuses": {
            "type": "textarea", "default": "failed", "options": ["completed", "failed", "cancelled"],
            "show_when": {"events": ["run_finished"]}, "level": "trigger",
        },
        "watched_agents": {"type": "textarea", "show_when": {"events": ["run_finished"]}, "level": "trigger"},
    },
}

# The file section that holds each level's fields.
LEVEL_SECTIONS = {"connector": "config", "trigger": "triggers", "result": "results", "call": "calls"}
SECTION_LEVELS = {"triggers": "trigger", "results": "result", "calls": "call"}

# Sections each type can fill: triggers start runs, results receive the results of runs and calls dial out for
# voice agents.
_TRIGGERS = ("triggers",)
_TRIGGERS_AND_RESULTS = ("triggers", "results")
_TRIGGERS_AND_CALLS = ("triggers", "calls")
CONNECTOR_SECTIONS: Dict[str, tuple[str, ...]] = {
    "http": _TRIGGERS_AND_RESULTS,
    "cron": _TRIGGERS,
    "kafka": _TRIGGERS_AND_RESULTS,
    "websocket": _TRIGGERS,
    "mcp": _TRIGGERS,
    "sqs": _TRIGGERS_AND_RESULTS,
    "s3": _TRIGGERS,
    "postgres": _TRIGGERS,
    "email": _TRIGGERS_AND_RESULTS,
    "stripe": _TRIGGERS,
    "telegram": _TRIGGERS_AND_RESULTS,
    "slack": _TRIGGERS_AND_RESULTS,
    "github": _TRIGGERS_AND_RESULTS,
    "twilio": _TRIGGERS_AND_CALLS,
    "twilio_messaging": _TRIGGERS_AND_RESULTS,
    "telnyx": _TRIGGERS_AND_CALLS,
    "telnyx_messaging": _TRIGGERS_AND_RESULTS,
    "sip": _TRIGGERS_AND_CALLS,
    "outlook": _TRIGGERS_AND_RESULTS,
    "rabbitmq": _TRIGGERS_AND_RESULTS,
    "mqtt": _TRIGGERS_AND_RESULTS,
    "azure_service_bus": _TRIGGERS_AND_RESULTS,
    "jira": _TRIGGERS_AND_RESULTS,
    "linear": _TRIGGERS_AND_RESULTS,
    "notion": _TRIGGERS_AND_RESULTS,
    "gitlab": _TRIGGERS_AND_RESULTS,
    "shopify": _TRIGGERS_AND_RESULTS,
    "pipedrive": _TRIGGERS_AND_RESULTS,
    "teams": _TRIGGERS_AND_RESULTS,
    "gmail": _TRIGGERS_AND_RESULTS,
    "google_sheets": _TRIGGERS_AND_RESULTS,
    "google_pubsub": _TRIGGERS_AND_RESULTS,
    "whatsapp": _TRIGGERS_AND_RESULTS,
    "instagram": _TRIGGERS_AND_RESULTS,
    "connic": _TRIGGERS,
}

# Types with an endpoint, which can serve it on a custom domain.
DOMAIN_TYPES = frozenset({"http", "mcp", "s3", "stripe", "websocket"})
# Types with an endpoint of their own or of their Connection, which allowed_ips can limit to some addresses.
ALLOWED_IPS_TYPES = frozenset({
    "http", "mcp", "s3", "stripe", "websocket", "telegram", "slack", "github", "jira", "google_pubsub", "linear",
    "notion", "shopify", "gitlab", "pipedrive", "teams", "twilio", "twilio_messaging", "telnyx", "telnyx_messaging",
    "whatsapp", "instagram", "sip",
})
BRIDGE_TYPES = frozenset({"http", "kafka", "sqs", "s3", "postgres", "email", "rabbitmq", "mqtt"})

_AWS =frozenset({"aws_access_key_id", "aws_secret_access_key", "endpoint_url", "bridge_id"})
_TWILIO = frozenset({"region", "account_sid", "auth_token"})
_TELNYX = frozenset({"api_key", "public_key"})
CONNECTION_FIELDS: Dict[str, frozenset[str]] = {
    "kafka": frozenset({
        "bootstrap_servers", "security_protocol", "sasl_mechanism", "sasl_username", "sasl_password",
        "ssl_ca_pem", "ssl_cert_pem", "ssl_key_pem", "ssl_password", "ssl_check_hostname", "bridge_id",
    }),
    "sqs": _AWS,
    "s3": _AWS,
    "postgres": frozenset({"host", "port", "database", "username", "password", "ssl_mode", "bridge_id"}),
    "email": frozenset({
        "imap_host", "imap_port", "imap_use_ssl", "imap_username", "imap_password", "imap_save_sent",
        "smtp_host", "smtp_port", "smtp_use_tls", "smtp_username", "smtp_password", "ssl_ca_pem", "bridge_id",
    }),
    "twilio": _TWILIO,
    "twilio_messaging": _TWILIO,
    "telnyx": _TELNYX,
    "telnyx_messaging": _TELNYX,
    # Slack and GitHub Connections are set up in the dashboard; these are the values that setup stores.
    "slack": frozenset({
        "app_name", "signing_secret", "bot_token", "bot_handle", "setup_status", "request_url_verified",
        "manifest_version", "credential_generation", "bot_token_validated_at", "uninstalled_at", "webhook_url",
        "manifest_json", "manifest_url", "bot_token_validated", "team_id", "team_name", "workspace_url", "bot_user_id",
        "bot_user_name", "bot_id", "app_id", "enterprise_id", "is_enterprise_install", "granted_scopes",
    }),
    "github": frozenset({
        "app_name", "organization", "private_key", "webhook_secret", "setup_status", "manifest_state", "manifest_json",
        "manifest_url", "webhook_url", "app_id", "app_slug", "client_id", "app_html_url", "owner_login",
    }),
    "outlook": frozenset({"tenant_id", "client_id", "client_secret"}),
    "rabbitmq": frozenset({"host", "port", "vhost", "username", "password", "use_tls", "ssl_ca_pem", "bridge_id"}),
    "mqtt": frozenset({
        "host", "port", "username", "password", "use_tls", "ssl_ca_pem", "ssl_cert_pem", "ssl_key_pem", "bridge_id",
    }),
    "azure_service_bus": frozenset({
        "namespace", "auth_method", "sas_key_name", "sas_key", "tenant_id", "client_id", "client_secret",
    }),
    "jira": frozenset({"site_url", "email", "api_token"}),
    "linear": frozenset({"api_key", "user_id", "workspace_name"}),
    "notion": frozenset({
        "integration_token", "accept_verification_token", "webhook_url", "verification_token", "subscription_verified",
        "bot_id", "workspace_name",
    }),
    "gitlab": frozenset({"base_url", "access_token", "user_id", "username"}),
    "shopify": frozenset({"shop_domain", "client_id", "client_secret"}),
    "pipedrive": frozenset({"company_domain", "api_token"}),
    "stripe": frozenset({"api_key", "livemode"}),
    "teams": frozenset({
        "app_name", "app_id", "tenant_id", "client_secret", "receive_all_channel_messages", "allow_message_reads",
        "allow_creating_channels", "messaging_endpoint", "package_version", "service_url", "teams",
    }),
    "gmail": frozenset({"service_account_key"}),
    "google_sheets": frozenset({"service_account_key"}),
    "google_pubsub": frozenset({"service_account_key"}),
    "whatsapp": frozenset({"app_id", "app_secret", "access_token", "waba_id", "verify_token"}),
    "instagram": frozenset({"app_secret", "access_token", "webhook_url", "verify_token"}),
    "telegram": frozenset({"bot_token"}),
    # connic Connections are set up in the dashboard, which stores the permissions they grant.
    "connic": frozenset({"permissions"}),
}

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


# Operations of each type's tools, as connic's tool catalogs define them.
TOOL_OPERATIONS: Dict[str, frozenset[str]] = {
    "azure_service_bus": frozenset({"send_message", "peek_messages", "cancel_scheduled_message"}),
    "connic": frozenset({
        "activate_deployment", "add_database_search_field", "approve_tool_call", "bulk_cancel_runs",
        "bulk_delete_sessions", "bulk_rerun_runs", "cancel_deployment", "cancel_run",
        "count_database_documents", "create_ab_test", "create_app_embed_link", "create_connector",
        "create_deployment", "create_file_download_link", "create_file_upload", "create_judge",
        "create_passkey", "create_retrieval_source", "create_user_credential_connect_link", "delete_ab_test",
        "delete_app_instance", "delete_connector", "delete_database_collection", "delete_database_documents",
        "delete_environment", "delete_file", "delete_judge", "delete_passkey", "delete_retrieval_entry",
        "delete_retrieval_namespace", "delete_retrieval_source", "delete_session", "deploy_anyway",
        "find_database_documents", "get_ab_test", "get_ab_test_comparison", "get_agent", "get_aggregate_stats",
        "get_app", "get_app_stats", "get_approval", "get_approval_config", "get_budget_agent_ranking",
        "get_budget_daily_cost", "get_budget_summary", "get_connector", "get_connector_run",
        "get_connector_stats", "get_database_collection_schema", "get_database_stats", "get_deployment",
        "get_environment", "get_environment_health", "get_environment_queued_count", "get_file",
        "get_file_stats", "get_judge", "get_judge_stats", "get_retrieval_entry", "get_retrieval_source",
        "get_retrieval_stats", "get_run", "get_runs_history", "import_database_documents", "link_connector",
        "list_ab_test_variants", "list_ab_tests", "list_agents", "list_app_embed_links", "list_app_instances",
        "list_approval_channel_routes", "list_approvals", "list_apps", "list_connector_links",
        "list_connector_logs", "list_connector_runs", "list_connectors", "list_database_collections",
        "list_database_search_fields", "list_deployment_runs", "list_deployment_tests", "list_deployments",
        "list_environments", "list_file_share_links", "list_files", "list_judge_runs", "list_judges",
        "list_logs", "list_passkeys", "list_retrieval_entries", "list_retrieval_namespaces",
        "list_retrieval_source_runs", "list_retrieval_sources", "list_runs", "list_sessions",
        "list_user_credential_users", "list_user_credentials", "preview_ab_test_plan",
        "purge_environment_queue", "record_run_costs", "redeploy_deployment", "reject_tool_call",
        "remove_database_search_field", "rerun_run", "reset_passkey", "revoke_app_embed_link",
        "revoke_file_share_link", "revoke_user_credential_user", "sync_retrieval_source", "trigger_judge",
        "trigger_judge_bulk", "unlink_connector", "update_ab_test", "update_app",
        "update_approval_channel_routes", "update_approval_config", "update_approval_routing_config",
        "update_connector", "update_connector_link", "update_database_documents", "update_environment",
        "update_file", "update_judge", "update_retrieval_source", "upload_retrieval_file",
        "upload_retrieval_text", "write_file",
    }),
    "email": frozenset({
        "list_folders", "search_messages", "get_message", "get_thread", "get_attachment", "create_draft",
        "send_email", "reply_email", "forward_email", "create_folder", "move_message", "copy_message",
        "delete_message", "set_flags",
    }),
    "github": frozenset({
        "create_comment", "create_issue", "get_issue", "list_issue_comments", "get_pull_request", "list_pr_files",
        "list_pr_reviews", "search_issues", "get_file", "compare", "list_commits", "search_code", "update_issue",
        "add_labels", "remove_label", "add_assignees", "add_sub_issue", "request_reviewers", "submit_review",
        "approve_pull_request", "list_issues", "list_labels", "list_milestones", "list_assignees", "update_comment",
        "reply_to_review_comment", "add_reaction", "create_pull_request", "merge_pull_request", "dismiss_review",
        "list_review_threads", "resolve_review_thread", "list_check_runs", "get_commit_status", "list_workflow_runs",
        "list_workflow_jobs", "get_job_log", "rerun_failed_jobs", "dispatch_workflow", "get_commit", "list_branches",
        "create_branch", "create_or_update_file", "list_releases", "get_release", "list_discussions",
        "get_discussion", "add_discussion_comment",
    }),
    "gitlab": frozenset({
        "create_comment", "get_issue", "get_merge_request", "list_notes", "get_mr_diffs", "get_file", "search",
        "list_labels", "update_issue", "update_merge_request", "link_issues", "create_issue", "list_issues",
        "list_milestones", "list_related_merge_requests", "list_merge_requests", "create_merge_request",
        "approve_merge_request", "unapprove_merge_request", "merge_merge_request", "list_discussions",
        "create_mr_thread", "reply_to_discussion", "resolve_discussion", "add_award_emoji", "list_members",
        "list_tree", "list_commits", "compare", "create_branch", "create_commit", "list_pipelines",
        "list_pipeline_jobs", "get_job_log", "get_commit_statuses", "retry_pipeline", "create_pipeline",
        "list_releases", "list_wiki_pages", "get_wiki_page",
    }),
    "gmail": frozenset({
        "search_threads", "get_thread", "get_message", "get_attachment", "list_history", "list_labels",
        "list_filters", "list_drafts", "get_draft", "create_draft", "update_draft", "send_draft", "delete_draft",
        "send_email", "reply_email", "forward_email", "label_message", "unlabel_message", "label_thread",
        "unlabel_thread", "update_message_labels", "create_label", "update_label", "mark_message_spam",
        "unmark_message_spam", "mark_thread_spam", "unmark_thread_spam", "untrash_message", "untrash_thread",
        "get_auto_reply", "set_auto_reply",
    }),
    "google_pubsub": frozenset({"publish"}),
    "google_sheets": frozenset({
        "list_sheets", "get_sheet_info", "read_rows", "get_row", "find_rows", "read_range", "read_formulas",
        "append_row", "append_rows", "update_row", "find_and_update", "insert_rows", "delete_rows", "sort_rows",
        "update_range", "set_formulas", "clear_range", "add_sheet",
    }),
    "http": frozenset({"send"}),
    "instagram": frozenset({
        "send_message", "send_reaction", "send_sender_action", "send_private_reply", "list_conversations",
        "list_messages", "get_message", "get_user_profile", "get_ice_breakers", "set_ice_breakers",
        "delete_ice_breakers", "get_persistent_menu", "set_persistent_menu", "delete_persistent_menu", "get_account",
        "list_media", "list_stories", "list_tagged_media", "get_media", "set_comments_enabled", "list_comments",
        "get_comment", "list_comment_replies", "create_comment", "reply_to_comment", "hide_comment", "delete_comment",
        "get_mentioned_media", "get_mentioned_comment", "reply_to_mention", "create_media_container",
        "get_container_status", "publish_media", "get_publishing_limit", "get_account_insights", "get_media_insights",
        "search_hashtag", "list_hashtag_media", "list_recently_searched_hashtags",
    }),
    "jira": frozenset({
        "add_comment", "create_issue", "get_issue", "search_issues", "list_comments", "list_transitions",
        "get_changelog", "find_assignable_users", "get_edit_meta", "transition_issue", "assign_issue", "update_fields",
        "create_subtask", "link_issues", "add_internal_comment", "update_comment", "delete_comment", "get_create_meta",
        "list_projects", "search_users", "list_link_types", "add_remote_link", "get_attachment", "add_attachment",
        "list_worklogs", "add_worklog", "list_watchers", "add_watcher", "remove_watcher", "list_sprints",
        "move_issues_to_sprint", "list_request_types", "get_request_type_fields", "create_customer_request",
        "get_request_sla", "add_request_participants",
    }),
    "kafka": frozenset({"publish", "read_messages", "get_consumer_lag"}),
    "linear": frozenset({
        "create_comment", "create_issue", "get_issue", "search_issues", "list_issues", "list_comments",
        "list_workflow_states", "list_labels", "list_members", "list_teams", "list_projects", "list_cycles",
        "list_customers", "search_documents", "update_issue", "add_label", "remove_label", "create_sub_issue",
        "relate_issues", "archive_issue", "link_url", "create_customer_request", "update_comment", "resolve_comment",
        "create_document", "create_project_update", "create_label", "upload_file",
    }),
    "mqtt": frozenset({"read_retained_message", "publish", "request", "clear_retained_message"}),
    "notion": frozenset({
        "get_page", "search", "query_data_source", "get_data_source", "list_comments", "get_block_children",
        "list_users", "get_file", "update_page_properties", "create_comment", "update_comment", "delete_comment",
        "create_page", "edit_page_content", "append_blocks", "move_page", "trash_page", "upload_file",
        "create_data_source",
    }),
    "outlook": frozenset({
        "search_messages", "get_message", "get_conversation", "list_folders", "list_attachments", "get_attachment",
        "create_draft", "create_reply_draft", "create_forward_draft", "update_draft", "add_attachment", "send_draft",
        "send_email", "reply_email", "forward_email", "move_message", "update_message", "delete_message",
        "create_folder", "list_categories", "get_schedule", "list_events", "create_event", "get_auto_reply",
        "set_auto_reply",
    }),
    "pipedrive": frozenset({
        "search_persons", "search_organizations", "search_deals", "search_leads", "search_products", "get_deal",
        "get_person", "get_organization", "get_lead", "list_deals", "list_pipelines", "list_stages", "list_deal_fields",
        "list_deal_products", "get_deal_history", "list_activities", "list_notes", "list_mail_messages", "list_files",
        "download_file", "list_users", "list_filters", "update_deal", "create_deal", "add_deal_product", "create_lead",
        "update_lead", "convert_lead_to_deal", "create_person", "update_person", "merge_persons", "create_organization",
        "update_organization", "create_activity", "update_activity", "add_note", "update_note",
    }),
    "postgres": frozenset({
        "list_tables", "describe_table", "find_rows", "run_sql", "insert_row", "update_row", "upsert_row", "delete_row",
        "run_statement",
    }),
    "rabbitmq": frozenset({"publish", "get_queue_depth"}),
    "s3": frozenset({
        "list_objects", "list_object_versions", "get_object_info", "get_object_tags", "read_object",
        "save_object_to_files", "get_download_link", "get_upload_link", "put_text_object", "put_object_from_files",
        "copy_object", "move_object", "restore_object_version", "set_object_tags", "delete_object",
    }),
    "shopify": frozenset({
        "get_order", "find_orders", "list_order_events", "list_returnable_items", "list_returns", "get_customer",
        "search_customers", "search_products", "get_product", "get_inventory", "list_abandoned_checkouts",
        "update_shipping_address", "add_tracking", "hold_fulfillment", "release_fulfillment_hold", "create_draft_order",
        "send_draft_order_invoice", "complete_draft_order", "cancel_order", "create_refund", "update_order_tags_and_note",
        "edit_order", "mark_order_as_paid", "create_return", "approve_return", "decline_return", "update_customer",
        "issue_store_credit", "update_product", "adjust_inventory", "create_discount_code", "create_gift_card",
    }),
    "slack": frozenset({
        "post_message", "schedule_message", "delete_scheduled_message", "get_thread", "get_channel_history",
        "search_messages", "get_permalink", "get_user", "find_user_by_email", "list_users", "list_user_groups",
        "list_channels", "list_all_channels", "get_channel_info", "join_channel", "create_channel",
        "invite_to_channel", "add_bookmark", "get_file", "upload_file", "create_canvas", "add_reaction",
        "remove_reaction", "get_reactions", "pin_message", "update_message", "delete_message", "post_ephemeral",
        "set_thread_status", "open_dm",
    }),
    "sqs": frozenset({"send_message", "get_queue_stats", "redrive_dead_letters"}),
    "stripe": frozenset({
        "find_customer", "list_invoices", "get_invoice", "preview_invoice", "list_payments", "get_payment",
        "search_payments", "list_subscriptions", "list_prices", "list_coupons", "list_refunds", "list_disputes",
        "list_balance_transactions", "update_customer", "update_customer_metadata", "credit_customer_balance",
        "create_portal_session", "create_refund", "create_payment_link", "update_subscription", "cancel_subscription",
        "create_promotion_code", "create_invoice_item", "finalize_invoice", "send_invoice", "void_invoice",
        "create_credit_note", "update_dispute_evidence",
    }),
    "teams": frozenset({
        "send_message", "post_message", "send_direct_message", "send_card", "send_image", "get_thread", "get_message",
        "get_channel_messages", "get_chat_messages", "save_image", "list_members", "list_channels", "create_channel",
        "update_message", "delete_message",
    }),
    "telegram": frozenset({
        "send_message", "send_file", "edit_message", "copy_message", "forward_message", "answer_callback_query",
        "send_chat_action", "set_reaction", "get_file", "get_chat", "get_chat_member", "get_chat_administrators",
        "delete_message", "ban_chat_member", "unban_chat_member", "restrict_chat_member", "pin_chat_message",
        "unpin_chat_message", "create_chat_invite_link", "approve_chat_join_request", "decline_chat_join_request",
    }),
    "telnyx": frozenset({"list_calls", "list_recordings", "list_recording_transcriptions"}),
    "telnyx_messaging": frozenset({
        "send_message", "send_interactive_message", "schedule_message", "cancel_scheduled_message", "get_message",
        "list_messages", "lookup_phone_number", "list_whatsapp_templates", "get_whatsapp_business_profile",
        "start_verification", "check_verification",
    }),
    "twilio": frozenset({"list_calls", "list_recordings", "get_recording"}),
    "twilio_messaging": frozenset({
        "send_message", "schedule_message", "cancel_scheduled_message", "list_messages", "get_message",
        "get_message_media", "redact_message", "delete_message", "show_typing_indicator", "list_content_templates",
        "lookup_phone_number", "lookup_phone_number_data", "start_verification", "check_verification",
    }),
    "whatsapp": frozenset({
        "send_message", "send_interactive_message", "send_reaction", "mark_as_read", "get_media",
        "list_message_templates", "get_phone_number_status", "get_business_profile", "block_user", "unblock_user",
        "list_blocked_users",
    }),
}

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
