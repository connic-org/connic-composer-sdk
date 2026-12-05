from textwrap import dedent

import pytest
import yaml
from pydantic import ValidationError

from connic import cli
from connic.connector_fields import check_config, check_entry
from connic.connector_schema import ConnectorFile
from connic.loader import ProjectLoader


def write_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(content).strip() + "\n")


def write_agents(project):
    write_file(
        project / "agents" / "order-processor.yaml",
        """
        version: "1.0"
        name: order-processor
        description: Processes order events
        model: openai/gpt-4o
        system_prompt: Process the order.
        """,
    )
    write_file(
        project / "agents" / "audit-logger.yaml",
        """
        version: "1.0"
        name: audit-logger
        description: Logs audit events
        model: openai/gpt-4o
        system_prompt: Log the event.
        """,
    )
    write_file(
        project / "agents" / "phone-agent.yaml",
        """
        version: "1.0"
        name: phone-agent
        description: Answers calls
        model: gemini/gemini-3.1-flash-live-preview
        system_prompt: Help the caller.
        voice_config:
          voice: Kore
        """,
    )


def load(project):
    loader = ProjectLoader(str(project), validation_only=True)
    connectors = loader.load_connectors(loader.load_agents())
    return connectors, loader._load_errors


def connector(**data):
    return ConnectorFile.model_validate({"key": "order-events", **data})


def test_loads_connector_with_environment_overrides(tmp_path):
    write_agents(tmp_path)
    write_file(
        tmp_path / "connectors" / "order-events.yaml",
        """
        type: kafka
        connection: orders-kafka-staging
        bridge: staging-cluster
        config:
          topic: ${ORDER_EVENTS_TOPIC}
          auto_offset_reset: latest
        triggers:
          - order-processor
          - agent: audit-logger
            files_required: true
        environments:
          Staging:
          Production:
            name: Order events (prod)
            connection: orders-kafka-prod
            config:
              group_id: connic-orders-prod
        """,
    )

    connectors, errors = load(tmp_path)

    assert errors == []
    order_events = connectors["order-events"]
    staging = order_events.for_environment("Staging")
    assert staging["name"] == "order-events"
    assert staging["connection"] == "orders-kafka-staging"
    assert staging["bridge"] == "staging-cluster"
    assert staging["config"] == {"topic": "${ORDER_EVENTS_TOPIC}", "auto_offset_reset": "latest"}
    assert staging["triggers"] == [
        {"agent": "order-processor", "settings": {}, "files_required": False},
        {"agent": "audit-logger", "settings": {}, "files_required": True},
    ]
    production = order_events.for_environment("Production")
    assert production["name"] == "Order events (prod)"
    assert production["connection"] == "orders-kafka-prod"
    assert production["bridge"] == "staging-cluster"
    assert production["config"] == {
        "topic": "${ORDER_EVENTS_TOPIC}",
        "auto_offset_reset": "latest",
        "group_id": "connic-orders-prod",
    }
    assert order_events.for_environment("Development") is None


def test_new_shape_file_validates_and_normalizes():
    bot = connector(
        type="telegram",
        name="Support bot",
        connection="support-bot",
        triggers=[{"agent": "order-processor", "allowed_user_ids": ["123456789"], "files_required": True}],
        results=[
            "order-processor",
            {"agent": "audit-logger", "chat_id": "${AUDIT_CHAT_ID}", "source": ["order-events", "acme-jira"]},
        ],
    )

    assert bot.for_environment("Production") == {
        "key": "order-events",
        "type": "telegram",
        "name": "Support bot",
        "connection": "support-bot",
        "bridge": None,
        "domain": None,
        "config": {},
        "triggers": [{"agent": "order-processor", "settings": {"allowed_user_ids": ["123456789"]}, "files_required": True}],
        "results": [
            {"agent": "order-processor", "settings": {}, "source": None},
            {"agent": "audit-logger", "settings": {"chat_id": "${AUDIT_CHAT_ID}"}, "source": ["order-events", "acme-jira"]},
        ],
        "calls": [],
        "actions": [],
        "apps_only": False,
    }
    assert bot.deprecations() == []


def test_connector_without_entries_or_environments_deploys_everywhere_with_defaults():
    webhook = connector(type="webhook", config={"sync": True}, triggers=["order-processor"])
    # Without triggers, results or calls a connector only serves its tools.
    jira = connector(type="jira", connection="acme-jira")

    assert webhook.type == "http"
    assert webhook.for_environment("Production")["name"] == "order-events"
    assert check_config("http", webhook.config)["sync"] is True
    assert (jira.for_environment("Production")["triggers"], jira.for_environment("Production")["results"]) == ([], [])


def test_dev_environments_get_the_dev_overrides_unless_environments_names_them():
    kafka = connector(
        type="kafka",
        connection="orders-kafka-staging",
        config={"topic": "orders"},
        triggers=["order-processor"],
        results=["audit-logger"],
        environments={
            "Production": {"config": {"group_id": "prod"}},
            "Sandbox": {"config": {"group_id": "sandbox"}, "triggers": ["audit-logger"]},
        },
        dev={"config": {"group_id": "dev"}, "results": []},
    )

    dev = kafka.for_environment("test-quick-fox-1a2b", dev=True)
    assert dev["config"] == {"topic": "orders", "group_id": "dev"}
    assert ([trigger["agent"] for trigger in dev["triggers"]], dev["results"]) == (["order-processor"], [])
    sandbox = kafka.for_environment("Sandbox", dev=True)
    assert sandbox["config"]["group_id"] == "sandbox"
    assert [trigger["agent"] for trigger in sandbox["triggers"]] == ["audit-logger"]
    assert [result["agent"] for result in sandbox["results"]] == ["audit-logger"]
    assert kafka.for_environment("Staging") is None
    assert kafka.model_copy(update={"dev": None}).for_environment("test-quick-fox-1a2b", dev=True) is None
    with pytest.raises(ValidationError, match="dev: config.connection_id isn't allowed; use connection instead"):
        connector(
            type="kafka",
            connection="orders-kafka",
            config={"topic": "orders"},
            triggers=["order-processor"],
            dev={"config": {"connection_id": "abc"}},
        )


@pytest.mark.parametrize(
    "data,message",
    [
        ({"type": "github", "config": {"repository": "acme/api"}}, "github connectors need a connection"),
        ({"type": "discord"}, "unknown connector type 'discord'"),
        ({"type": "webhook", "config": {"secret": "abc"}}, "config.secret is generated by connic"),
        ({"type": "kafka", "connection": "orders-kafka", "config": {"topic": "t", "bridge_id": "b"}},
         "config.bridge_id isn't allowed; set the Bridge on the connection instead"),
        ({"type": "webhook", "config": {"outbound_url": "https://e.com", "bridge_id": "b"}},
         "config.bridge_id isn't allowed; use bridge instead"),
        ({"type": "cron", "config": {"_pause_reason": "x"}}, "config._pause_reason is reserved for connic"),
        ({"type": "kafka", "config": {"topic": "t"}}, "kafka connectors need a connection"),
        ({"type": "cron", "connection": "orders-kafka"}, "cron connectors don't use a connection"),
        ({"type": "cron", "bridge": "cluster"}, "cron connectors don't support a bridge"),
        ({"type": "cron", "domain": "hooks.example.com"}, "cron connectors don't support a custom domain"),
        ({"type": "telegram", "connection": "support-bot", "domain": "hooks.example.com"},
         "telegram connectors don't support a custom domain"),
        ({"type": "cron", "config": {"prompt": "${context.user}"}}, "is not a variable reference"),
        ({"type": "cron", "config": {"prompt": "${TOPIC"}}, "unterminated '${' variable reference"),
        ({"type": "cron", "name": "Orders ${ENV}"}, "name can't use ${...}"),
        ({"type": "cron", "config": {"schedule": "0 2 * * *"}, "triggers": ["${AGENT}"]}, "agent name can't use ${...}"),
        ({"type": "webhook", "triggers": ["order-processor", "order-processor"]},
         "triggers: agent 'order-processor' is listed twice"),
        ({"type": "webhook", "triggers": [{"name": "order-processor"}]}, "Field required"),
        ({"type": "cron", "environments": {}}, "environments must list at least one environment"),
        ({"type": "cron", "schedule": "* * * * *"}, "Extra inputs are not permitted"),
        ({"type": "webhook", "name": "x" * 201}, "String should have at most 200 characters"),
        ({"type": "cron", "config": {"schedule": "0 2 * * *"},
          "triggers": [{"agent": "order-processor", "files_required": True}]},
         "triggers: agent 'order-processor': cron connectors don't receive files, so files_required can't be true"),
        ({"type": "cron", "config": {"schedule": "0 2 * * *"}, "results": ["order-processor"]},
         "cron connectors can't send results"),
        ({"type": "telegram", "connection": "support-bot", "calls": ["order-processor"]},
         "telegram connectors can't place calls"),
        ({"type": "webhook", "config": {"outbound_url": "https://e.com"},
          "results": [{"agent": "order-processor", "source": []}]},
         "results: agent 'order-processor': source must list at least one connector key"),
        ({"type": "webhook", "config": {"outbound_url": "https://e.com"},
          "results": [{"agent": "order-processor", "source": ["orders", "orders"]}]},
         "results: agent 'order-processor': source lists 'orders' twice"),
        # Files in the old shape
        ({"type": "kafka", "connection": "orders-kafka", "agents": ["order-processor"]},
         "mode is required for kafka connectors"),
        ({"type": "cron", "mode": "outbound", "agents": ["order-processor"]},
         "cron connectors support mode inbound, not 'outbound'"),
        ({"type": "jira", "mode": "tools", "connection": "acme-jira", "agents": ["order-processor"]},
         "jira connectors support mode inbound, outbound, not 'tools'"),
        ({"type": "webhook", "mode": "sync", "agents": []}, "link at least one agent"),
        ({"type": "webhook", "mode": "sync", "agents": ["order-processor", "order-processor"]},
         "agent 'order-processor' is linked twice"),
        ({"type": "webhook", "mode": "sync",
          "agents": [{"name": "order-processor", "outbound": {"usage": "automatic"}}]},
         "outbound settings need an outbound connector"),
        ({"type": "webhook", "mode": "outbound", "config": {"outbound_url": "https://e.com"},
          "agents": [{"name": "order-processor", "outbound": {"usage": "middleware"}}]},
         "action_name must start with a lowercase letter"),
        ({"type": "webhook", "mode": "outbound", "config": {"outbound_url": "https://e.com"},
          "agents": [{"name": "order-processor", "files_required": True}]},
         "agent 'order-processor': outbound connectors don't receive files"),
        # connic never had the old shape.
        ({"type": "connic", "connection": "ops-watch", "agents": ["order-processor"]},
         "connic connectors don't use mode and agents; list the agents they start under triggers"),
        ({"type": "connic", "mode": "inbound", "connection": "ops-watch"},
         "connic connectors don't use mode and agents; list the agents they start under triggers"),
        # Both shapes in one file
        ({"type": "cron", "mode": "inbound", "config": {"schedule": "0 2 * * *"}, "triggers": ["order-processor"]},
         "the file mixes mode and agents with triggers, results and calls"),
        ({"type": "cron", "config": {"schedule": "0 2 * * *"}, "triggers": ["order-processor"],
          "environments": {"Production": {"agents": ["audit-logger"]}}},
         "the file mixes mode and agents with triggers, results and calls"),
    ],
)
def test_rejects_invalid_connector(data, message):
    if not {"mode", "agents", "triggers", "results", "calls"} & set(data):
        data = {**data, "triggers": ["order-processor"]}

    with pytest.raises(ValidationError) as exc_info:
        connector(**data)

    assert message in str(exc_info.value)


def test_environment_override_is_validated():
    with pytest.raises(ValidationError) as exc_info:
        connector(
            type="kafka",
            connection="orders-kafka",
            config={"topic": "orders"},
            triggers=["order-processor"],
            environments={"Production": {"config": {"connection_id": "abc"}}},
        )

    assert "environment 'Production': config.connection_id isn't allowed; use connection instead" in str(
        exc_info.value
    )


KAFKA = {"type": "kafka", "connection": "orders-kafka"}
SQS = {"type": "sqs", "connection": "orders-sqs", "config": {"queue_url": "https://sqs.eu-central-1.amazonaws.com/1/q"}}
TWILIO_SMS = {"type": "twilio_messaging", "connection": "twilio-main"}
TELEGRAM = {"type": "telegram", "connection": "support-bot"}


@pytest.mark.parametrize(
    "data,message",
    [
        ({"type": "cron", "config": {"promt": "x"}}, "config.promt isn't a cron connector field"),
        ({"type": "cron", "config": {}}, "config.schedule is required"),
        ({**KAFKA, "config": {"topic": "t", "bootstrap_servers": "k:9092"}},
         "config.bootstrap_servers belongs to the connection"),
        ({"type": "webhook", "domain": "hooks.example.com", "config": {"domain_id": "d"}},
         "config.domain_id isn't allowed; use domain instead"),
        ({"type": "webhook", "config": {"webhook_url": "https://x"}},
         "config.webhook_url isn't a http connector field"),
        ({"type": "webhook", "config": {"rate_limit_per_minute": 60}},
         "config.rate_limit_per_minute isn't allowed; use config.rate_limit.total instead"),
        ({"type": "webhook", "config": {"rate_limit": {"per_minute": 60}}},
         "config.rate_limit.per_minute isn't a rate limit field"),
        ({**KAFKA, "config": {"topic": "t", "sync": True}}, "config.sync isn't a kafka connector field"),
        # Settings of triggers, results and calls sit on their entries
        ({**SQS, "config": {**SQS["config"], "message_group_id": "g"}},
         "config.message_group_id is a result setting; put it under results"),
        ({"type": "s3", "config": {"bucket_name": "b", "prefix": "in/"}},
         "config.prefix is a trigger setting; put it under triggers"),
        ({**TELEGRAM, "config": {"allowed_user_ids": "1"}},
         "config.allowed_user_ids is a trigger setting; put it under triggers"),
        ({**TELEGRAM, "results": [{"agent": "order-processor", "allowed_user_ids": ["1"]}]},
         "results: agent 'order-processor': allowed_user_ids is a trigger setting; put it under triggers"),
        ({"type": "s3", "config": {"bucket_name": "b"}, "triggers": [{"agent": "order-processor", "bucket_name": "c"}]},
         "triggers: agent 'order-processor': bucket_name is a connector setting; put it under config"),
        ({**TELEGRAM, "triggers": [{"agent": "order-processor", "colour": "red"}]},
         "triggers: agent 'order-processor': colour isn't a telegram trigger field"),
        ({**TELEGRAM, "triggers": [{"agent": "order-processor", "bot_token": "${BOT_TOKEN}"}]},
         "triggers: agent 'order-processor': bot_token belongs to the connection"),
        ({"type": "telnyx_messaging", "connection": "telnyx", "config": {"sender": "+4930123456"},
          "results": [{"agent": "order-processor", "whatsapp_template": {"name": "hi"}}]},
         "results: agent 'order-processor': whatsapp_template only applies when config.channel is whatsapp"),
        # Connector settings that some sections need, and settings each entry needs
        ({"type": "webhook", "results": ["order-processor"]}, "config.outbound_url is required for results"),
        ({"type": "email", "connection": "smtp", "results": ["order-processor"]},
         "config.from_address is required for results"),
        ({"type": "postgres", "connection": "db"}, "config.channel is required for triggers"),
        ({"type": "rabbitmq", "connection": "mq"}, "config.queue is required for triggers"),
        ({"type": "azure_service_bus", "connection": "sb", "config": {"entity_type": "topic", "topic": "orders"}},
         "config.subscription is required for triggers"),
        ({"type": "mqtt", "connection": "mq", "results": ["order-processor"]},
         "results: agent 'order-processor': topic is required"),
        ({"type": "jira", "connection": "acme-jira", "triggers": [{"agent": "order-processor", "events": ["jira:issue_created"]}]},
         "triggers: agent 'order-processor': jql is required"),
        ({"type": "gitlab", "connection": "acme-gitlab"}, "config.project is required for triggers"),
        ({"type": "webhook", "bridge": "cluster"}, "http connectors use a bridge only to reach config.outbound_url"),
        # Values that don't match the field type
        ({"type": "websocket", "config": {"session_timeout": "soon"}}, "config.session_timeout must be a whole number"),
        ({"type": "websocket", "config": {"session_timeout": 10}}, "config.session_timeout must be between 60 and 86400"),
        ({"type": "webhook", "config": {"rate_limit": {"total": 5000}}},
         "config.rate_limit.total must be between 0 and 1000"),
        ({"type": "webhook", "config": {"require_auth": "no"}}, "config.require_auth must be true or false"),
        ({"type": "webhook", "config": {"sync": "yes"}}, "config.sync must be true or false"),
        ({**KAFKA, "config": {"topic": "t", "auto_offset_reset": "newest"}},
         "config.auto_offset_reset must be one of latest, earliest"),
        ({**TELEGRAM, "results": [{"agent": "order-processor", "chat_id": 1.5}]},
         "results: agent 'order-processor': chat_id must be a string; put values such as phone numbers and IDs in quotes"),
        ({**TWILIO_SMS, "config": {"sender": 4930123456}}, "config.sender must be a string"),
        ({**TELEGRAM, "triggers": [{"agent": "order-processor", "allowed_user_ids": [123]}]},
         "triggers: agent 'order-processor': allowed_user_ids[0] must be a string; put it in quotes"),
        ({**TELEGRAM, "results": [{"agent": "order-processor", "chat_id": "${CHAT"}]},
         "results: agent 'order-processor': chat_id: unterminated '${' variable reference"),
        ({"type": "twilio", "connection": "twilio-main", "config": {"phone_number": 4930123456}, "triggers": ["phone-agent"]},
         "config.phone_number must be a string"),
        ({"type": "stripe", "config": {"webhook_secret": "whsec_literal"}}, "config.webhook_secret is a secret"),
        # A sixth field would be read as seconds at the end, so "0 0 9 * * *" would run on the 9th.
        ({"type": "cron", "config": {"schedule": "0 0 9 * * *"}}, "config.schedule must have five fields"),
        ({"type": "cron", "config": {"schedule": "0 9 * *"}}, "config.schedule must have five fields"),
        ({"type": "cron", "config": {"schedule": "@reboot"}}, "config.schedule must have five fields"),
        ({"type": "s3", "connection": "uploads", "config": {"bucket_name": "b", "include_content": True}},
         "config.region is required"),
        ({"type": "s3", "config": {"bucket_name": "b", "include_content": True, "region": "eu-central-1"}},
         "s3 connectors need a connection to include file content"),
        ({"type": "s3", "config": {"bucket_name": "b", "aws_access_key_id": "AKIA"}},
         "config.aws_access_key_id belongs to the connection"),
        ({**SQS, "config": {**SQS["config"], "region": "eu-central-1"}},
         "config.region isn't a sqs connector field"),
        ({"type": "webhook", "config": {"rate_limit": {"per_key": 10}}},
         "config.rate_limit.key is required when config.rate_limit.per_key is set"),
        # Without a bridge, http connectors send results to a public HTTPS URL on port 443.
        ({"type": "webhook", "config": {"outbound_url": "http://example.com/r"}, "results": ["order-processor"]},
         "config.outbound_url must be an https:// URL"),
        ({"type": "webhook", "config": {"outbound_url": "https://example.com:8443/r"}, "results": ["order-processor"]},
         "config.outbound_url must use port 443"),
        ({"type": "webhook", "config": {"outbound_url": "https://user:pw@example.com/r"}, "results": ["order-processor"]},
         "config.outbound_url must not include credentials"),
        ({**TELEGRAM, "triggers": [{"agent": "order-processor", "allowed_user_ids": "123, alice"}]},
         "triggers: agent 'order-processor': allowed_user_ids must list numeric Telegram user IDs such as 123456789; "
         "'alice' isn't one"),
        ({**TELEGRAM, "results": [{"agent": "order-processor", "chat_id": "@support"}]},
         "results: agent 'order-processor': chat_id must be a numeric Telegram chat ID"),
        # The bot token moved to the Connection.
        ({**TELEGRAM, "config": {"bot_token": "${BOT_TOKEN}"}}, "config.bot_token belongs to the connection"),
        ({"type": "connic", "connection": "ops-watch", "config": {"permissions": "runs.view"}},
         "config.permissions belongs to the connection"),
        ({"type": "telegram", "results": ["order-processor"]}, "telegram connectors need a connection"),
    ],
)
def test_rejects_invalid_config(data, message):
    if not {"triggers", "results", "calls"} & set(data):
        data = {**data, "triggers": ["order-processor"]}

    with pytest.raises(ValidationError) as exc_info:
        connector(**data)

    assert message in str(exc_info.value)


def test_config_accepts_variables_quoted_numbers_and_null_as_unset():
    websocket = connector(
        type="websocket",
        config={"session_timeout": "${SESSION_TIMEOUT}", "max_messages_per_session": "50", "streaming": None},
        triggers=["order-processor"],
    )

    assert websocket.for_environment("Production")["config"] == {
        "session_timeout": "${SESSION_TIMEOUT}",
        "max_messages_per_session": "50",
    }


@pytest.mark.parametrize("schedule", ["0 9 * * 1-5", "*/15 * * * *", "@daily", "${NIGHTLY_SCHEDULE}"])
def test_cron_schedule_has_five_fields_or_a_macro(schedule):
    nightly = connector(type="cron", config={"schedule": schedule}, triggers=["order-processor"])

    assert nightly.for_environment("Production")["config"]["schedule"] == schedule


def test_s3_connectors_need_a_connection_and_region_only_for_file_content():
    events_only = connector(
        type="s3", config={"bucket_name": "uploads"}, triggers=[{"agent": "order-processor", "prefix": "in/"}],
    )
    with_content = connector(
        type="s3",
        connection="uploads-aws",
        config={"bucket_name": "uploads", "include_content": True, "region": "eu-central-1"},
        triggers=["order-processor"],
    )

    assert events_only.for_environment("Production")["connection"] is None
    assert with_content.for_environment("Production")["config"]["region"] == "eu-central-1"
    assert events_only.deprecations() == with_content.deprecations() == []


def test_google_pubsub_connectors_need_a_connection_only_to_publish():
    push = connector(
        type="google_pubsub", config={"push_service_account": "push@acme.iam.gserviceaccount.com"},
        triggers=["order-processor"],
    )
    assert push.for_environment("Production")["connection"] is None

    with pytest.raises(ValidationError, match="google_pubsub connectors need a connection"):
        connector(
            type="google_pubsub", results=[{"agent": "order-processor", "topic": "projects/acme/topics/orders"}],
        )


def test_stripe_connectors_check_webhooks_without_a_connection():
    webhooks = connector(type="stripe", config={"webhook_secret": "${STRIPE_WEBHOOK_SECRET}"}, triggers=["billing"])

    assert webhooks.for_environment("Production")["connection"] is None


def test_whatsapp_names_its_number_by_phone_number_id():
    # Telnyx files name the number as phone_number instead; WhatsApp's own setting must not be relocated.
    whatsapp = connector(
        type="whatsapp", connection="whatsapp-main", config={"phone_number_id": "106540352242922"},
        triggers=["order-processor"],
    )

    assert whatsapp.for_environment("Production")["config"]["phone_number_id"] == "106540352242922"


def test_connector_level_bridge_and_s3_endpoint_are_deprecated_where_the_connection_holds_them():
    kafka = connector(**KAFKA, bridge="vpc", config={"topic": "orders"}, triggers=["order-processor"])
    s3 = connector(
        type="s3",
        connection="minio",
        bridge="vpc",
        config={"bucket_name": "uploads", "endpoint_url": "http://minio.internal:9000"},
        triggers=["order-processor"],
    )
    webhook = connector(
        type="webhook", bridge="vpc", config={"outbound_url": "http://hooks.internal"}, results=["order-processor"],
    )

    assert kafka.deprecations() == [
        "bridge is deprecated for kafka connectors; set the Bridge on the connection instead. "
        "Until April 30, 2027 the deploy accepts it only when it matches the connection's Bridge."
    ]
    assert [warning.split(";")[0] for warning in s3.deprecations()] == [
        "bridge is deprecated for s3 connectors",
        "config.endpoint_url is deprecated for s3 connectors",
    ]
    # The deploy compares the deprecated endpoint with the connection's, so the config check skips it.
    assert "endpoint_url" not in check_config("s3", s3.config)
    assert webhook.deprecations() == []


def test_outbound_url_rules_skip_bridges_and_variables():
    for bridge, url in ((None, "${RESULTS_URL}"), (None, "https://${RESULTS_HOST}:8443/r"), ("vpc", "http://hooks.internal:8080")):
        hook = connector(type="webhook", bridge=bridge, config={"outbound_url": url}, results=["order-processor"])
        assert hook.for_environment("Production")["config"]["outbound_url"] == url


def test_per_key_rate_limit_with_a_key_and_files_on_triggers_pass():
    hook = connector(
        type="webhook",
        config={"rate_limit": {"key": "X-Customer-Id", "per_key": 10}},
        triggers=[{"agent": "order-processor", "files_required": True}],
    )

    assert hook.for_environment("Production")["triggers"][0]["files_required"] is True
    assert check_config("http", {"rate_limit": {"per_key": "${PER_KEY}"}})["rate_limit_per_key_per_minute"] == "${PER_KEY}"


def test_telegram_ids_accept_numbers_lists_and_variables():
    assert connector(
        **TELEGRAM,
        triggers=[{"agent": "order-processor", "allowed_user_ids": ["123456789", "${SUPPORT_USER_ID}"]}],
        results=[{"agent": "order-processor", "chat_id": "-1001234567890"}],
    )


def test_telegram_files_from_before_connections_keep_the_token_in_config():
    bot = connector(type="telegram", config={"bot_token": "${BOT_TOKEN}"}, triggers=["order-processor"])

    assert check_config("telegram", bot.config, resolved=True)["bot_token"] == "${BOT_TOKEN}"
    assert [warning.split(";")[0] for warning in bot.deprecations()] == [
        "config.bot_token is deprecated for telegram connectors",
    ]


def test_telegram_chat_id_may_be_an_unquoted_number():
    bot = connector(**TELEGRAM, results=[{"agent": "order-processor", "chat_id": -1001234567890}])

    settings = bot.for_environment("Production")["results"][0]["settings"]
    assert check_entry("telegram", "result", settings, resolved=True)["chat_id"] == "-1001234567890"


def test_override_null_removes_bridge_domain_and_config_keys():
    staging_only = connector(
        type="kafka",
        connection="orders-kafka",
        bridge="vpc",
        config={"topic": "orders", "group_id": "connic-orders"},
        triggers=["order-processor"],
        environments={"Production": None, "Staging": {"bridge": None, "config": {"group_id": None}}},
    )
    webhook = connector(
        type="webhook",
        domain="hooks.example.com",
        triggers=["order-processor"],
        environments={"Staging": {"domain": None}},
    )

    production = staging_only.for_environment("Production")
    assert (production["bridge"], production["config"]) == ("vpc", {"topic": "orders", "group_id": "connic-orders"})
    staging = staging_only.for_environment("Staging")
    assert (staging["bridge"], staging["config"]) == (None, {"topic": "orders"})
    assert webhook.for_environment("Staging")["domain"] is None

    with pytest.raises(ValidationError) as exc_info:
        connector(**KAFKA, config={"topic": "t"}, triggers=["order-processor"], environments={"Staging": {"connection": None}})
    assert "environment 'Staging': kafka connectors need a connection" in str(exc_info.value)


@pytest.mark.parametrize(
    "config,triggers,message",
    [
        ({}, ["phone-agent"], "config.phone_number is required"),
        ({"phone_number": "030123456"}, ["phone-agent"], "must be in E.164 format"),
        ({"phone_number": {"number": "${HOTLINE_NUMBER}"}}, ["phone-agent"], "config.phone_number must be a string"),
        ({"phone_number_sid": "PN123", "phone_number": "+4930123456"}, ["phone-agent"],
         "config.phone_number_sid isn't allowed; use config.phone_number instead"),
        ({"phone_number": "+4930123456"}, ["phone-agent", "order-processor"],
         "twilio connectors answer calls with one voice agent; list only one under triggers"),
        ({"phone_number": "+4930123456"}, [{"agent": "phone-agent", "allowed_callers": "+4930999\n030123"}],
         "triggers: agent 'phone-agent': allowed_callers must list E.164 numbers such as +4930123456; '030123' isn't one"),
    ],
)
def test_rejects_invalid_voice_connector(config, triggers, message):
    with pytest.raises(ValidationError) as exc_info:
        connector(type="twilio", connection="twilio-main", config=config, triggers=triggers)

    assert message in str(exc_info.value)


def test_voice_connector_accepts_number_from_variable():
    voice = connector(
        type="twilio",
        connection="twilio-main",
        config={"phone_number": "${HOTLINE_NUMBER}"},
        triggers=[{"agent": "phone-agent", "allowed_callers": ["+4930999", "${OFFICE_NUMBER}"]}],
    )

    assert voice.for_environment("Production")["config"]["phone_number"] == "${HOTLINE_NUMBER}"


@pytest.mark.parametrize(
    "connector_type,config,call,error",
    [
        ("twilio", {}, {"to": "+4915112345678", "ring_seconds": 40}, None),
        ("twilio", {}, {"ring_seconds": 121}, "calls: agent 'phone-agent': ring_seconds must be between 5 and 120"),
        ("twilio", {}, {"fallback_number": "+4930999"},
         "calls: agent 'phone-agent': fallback_number is a trigger setting; put it under triggers"),
        ("telnyx", {"outbound_voice_profile_id": "1293384261075731499"}, {}, None),
        ("telnyx", {}, {}, "config.outbound_voice_profile_id is required for calls"),
    ],
)
def test_voice_number_answers_and_places_calls_with_their_own_settings(connector_type, config, call, error):
    data = dict(
        type=connector_type, connection="phones", config={"phone_number": "+4930123456", **config},
        triggers=["phone-agent"], calls=[{"agent": "phone-agent", **call}],
    )
    if error is None:
        assert connector(**data).for_environment("Production")["calls"] == [{"agent": "phone-agent", "settings": call}]
    else:
        with pytest.raises(ValidationError, match=error):
            connector(**data)


@pytest.mark.parametrize(
    "connector_type,phone_number,valid",
    [
        ("twilio", "PN" + "a" * 32, True),
        ("twilio", "PN123", False),
        ("telnyx", "1293384261075731499", True),
        ("telnyx", "PN" + "a" * 32, False),
    ],
)
def test_voice_connector_accepts_provider_number_ids(connector_type, phone_number, valid):
    data = dict(type=connector_type, connection="phones", config={"phone_number": phone_number}, triggers=["phone-agent"])

    if valid:
        assert connector(**data).for_environment("Production")["config"]["phone_number"] == phone_number
    else:
        with pytest.raises(ValidationError, match="must be in E.164 format such as"):
            connector(**data)


def test_check_config_and_check_entry_list_ignored_fields_instead_of_failing():
    ignored = []
    values = check_config(
        "email",
        {"mark_as_read": "false", "default_to": "a@example.com", "legacy": 1},
        resolved=True,
        ignored=ignored,
    )

    assert ignored == ["config.default_to", "config.legacy"]
    assert values["mark_as_read"] is False
    assert "default_to" not in values

    ignored = []
    settings = check_entry("telegram", "result", {"chat_id": -100, "allowed_user_ids": "1"}, resolved=True, ignored=ignored)
    assert (settings, ignored) == ({"chat_id": "-100"}, ["allowed_user_ids"])


@pytest.mark.parametrize(
    ("connector_type", "level", "settings", "config", "expected"),
    [
        ("jira", "result", {"project_key": "SUP"}, None, {"project_key": "SUP", "issue_type": "Task"}),
        ("twilio", "call", {"ring_seconds": "40"}, None, {"ring_seconds": 40}),
        ("telnyx_messaging", "result", {"whatsapp_template": {"name": "hi"}}, {"channel": "whatsapp"},
         {"whatsapp_template": {"name": "hi"}}),
        ("telnyx_messaging", "result", {"whatsapp_template": {"name": "hi"}}, {"channel": "sms"},
         "whatsapp_template only applies when config.channel is whatsapp"),
        ("jira", "trigger", {}, None, "jql is required"),
        ("s3", "trigger", {"event_types": "deleted"}, None, "event_types must be one of created, all"),
        ("telegram", "result", {"allowed_user_ids": "1"}, None,
         "allowed_user_ids is a trigger setting; put it under triggers"),
        ("connic", "trigger", {}, None, {"events": "run_finished", "statuses": "failed"}),
        ("connic", "trigger", {"events": "run_finished, judge_score_low", "watched_agents": ["order-processor"]}, None,
         {"events": "run_finished, judge_score_low", "watched_agents": ["order-processor"], "statuses": "failed"}),
        # Statuses and watched agents pick finished runs; left empty, they count as unset.
        ("connic", "trigger", {"events": ["build_failed"], "statuses": []}, None, {"events": ["build_failed"], "statuses": []}),
        ("connic", "trigger", {"events": ["build_failed"], "statuses": "completed"}, None,
         "statuses only applies when events include run_finished"),
        ("connic", "trigger", {"events": ["run_finished", "run_started"]}, None,
         "unknown event 'run_started'. Use run_finished, build_failed, "),
        ("connic", "trigger", {"statuses": "failed\npending"}, None,
         "unknown run status 'pending'. Use completed, failed, cancelled"),
        ("connic", "trigger", {"events": []}, None, "pick at least one event"),
        ("connic", "trigger", {"events": {"run_finished": True}}, None, "events must be a list"),
    ],
    ids=[
        "defaults", "number", "condition-met", "condition-unmet", "required", "option", "other-level",
        "connic-defaults", "connic-run-finished", "connic-without-run-finished", "connic-statuses-without-run-finished",
        "connic-unknown-event", "connic-unknown-status", "connic-no-events", "connic-events-mapping",
    ],
)
def test_check_entry_checks_the_settings_of_one_entry(connector_type, level, settings, config, expected):
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            check_entry(connector_type, level, settings, config=config, resolved=True)
    else:
        assert check_entry(connector_type, level, settings, config=config, resolved=True) == expected


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({**TELEGRAM, "mode": "inbound", "config": {"allowed_user_ids": ["123456789"]},
          "agents": ["order-processor", {"name": "audit-logger", "files_required": True}]},
         {"config": {}, "triggers": [
             {"agent": "order-processor", "settings": {"allowed_user_ids": ["123456789"]}, "files_required": False},
             {"agent": "audit-logger", "settings": {"allowed_user_ids": ["123456789"]}, "files_required": True},
         ], "results": []}),
        ({**TELEGRAM, "mode": "outbound", "config": {"chat_id": "-100"}, "agents": [
            "order-processor", {"name": "audit-logger", "outbound": {"usage": "automatic", "source": ["support"]}},
        ]},
         {"config": {}, "triggers": [], "results": [
             {"agent": "order-processor", "settings": {"chat_id": "-100"}, "source": None},
             {"agent": "audit-logger", "settings": {"chat_id": "-100"}, "source": ["support"]},
         ]}),
        ({"type": "webhook", "mode": "outbound", "config": {"outbound_url": "https://example.com/r"},
          "agents": [{"name": "order-processor", "outbound": {"usage": "agent_tool", "action_name": "notify"}}]},
         {"config": {"outbound_url": "https://example.com/r"}, "results": [], "actions": [
             {"agent": "order-processor", "outbound": {"usage": "agent_tool", "action_name": "notify"}, "settings": {}},
         ]}),
        ({"type": "webhook", "mode": "sync", "config": {"http_status_field": "status"}, "agents": ["order-processor"]},
         {"config": {"http_status_field": "status", "sync": True},
          "triggers": [{"agent": "order-processor", "settings": {}, "files_required": False}]}),
        ({"type": "mcp", "mode": "inbound", "agents": ["order-processor"]}, {"config": {"sync": False}}),
        ({"type": "twilio", "mode": "outbound", "connection": "twilio-main",
          "config": {"phone_number": "+4930123456", "to": "+4915112345678", "ring_seconds": 40}, "agents": ["phone-agent"]},
         {"config": {"phone_number": "+4930123456"}, "triggers": [],
          "calls": [{"agent": "phone-agent", "settings": {"to": "+4915112345678", "ring_seconds": 40}}]}),
        # Voice files from before outbound calls name no mode; they answer calls.
        ({"type": "twilio", "connection": "twilio-main", "config": {"phone_number": "+4930123456", "max_wait_seconds": 10},
          "agents": ["phone-agent"]},
         {"triggers": [{"agent": "phone-agent", "settings": {"max_wait_seconds": 10}, "files_required": False}], "calls": []}),
        # Outbound GitLab files had no project.
        ({"type": "gitlab", "mode": "outbound", "connection": "acme-gitlab", "agents": [
            "order-processor", {"name": "audit-logger", "outbound": {"usage": "agent_tool", "action_name": "comment"}},
        ]},
         {"config": {}, "results": [{"agent": "order-processor", "settings": {}, "source": None}], "actions": [
             {"agent": "audit-logger", "outbound": {"usage": "agent_tool", "action_name": "comment"}, "settings": {}},
         ]}),
    ],
    ids=[
        "inbound", "automatic-outbound", "agent-tool", "sync", "mcp-inbound", "outbound-voice", "voice-without-mode",
        "gitlab-outbound-without-project",
    ],
)
def test_old_shape_files_convert_with_a_deprecation_warning(data, expected):
    old = connector(**data)

    spec = old.for_environment("Production")
    assert {key: spec[key] for key in expected} == expected
    assert "mode and agents are deprecated" in old.deprecations()[0]
    assert "April 30, 2027" in old.deprecations()[0]


@pytest.mark.parametrize(
    ("base", "old"),
    [
        (TELEGRAM, {"mode": "inbound", "config": {"allowed_user_ids": ["123456789"]},
                    "agents": ["order-processor", {"name": "audit-logger", "files_required": True}]}),
        (TELEGRAM, {"mode": "outbound", "config": {"chat_id": "-100"},
                    "agents": [{"name": "order-processor", "outbound": {"usage": "automatic", "source": ["support"]}}]}),
        ({"type": "webhook"}, {"mode": "sync", "agents": ["order-processor"]}),
        ({"type": "twilio", "connection": "twilio-main", "config": {"phone_number": "+4930123456"}},
         {"mode": "outbound", "config": {"phone_number": "+4930123456", "to": "+4915112345678"}, "agents": ["phone-agent"]}),
        (TELEGRAM, {"mode": "inbound", "environments": {
            "Staging": {"agents": ["order-processor"]},
            "Production": {"agents": ["audit-logger"], "config": {"allowed_user_ids": ["123456789"]}},
        }}),
        # Only GitLab triggers need the project.
        ({"type": "gitlab", "connection": "acme-gitlab"}, {"mode": "outbound", "agents": ["order-processor"]}),
    ],
    ids=["inbound", "outbound", "sync", "outbound-voice", "agents-per-environment", "gitlab-outbound-without-project"],
)
def test_old_shape_deprecation_shows_a_file_that_deploys_the_same(base, old):
    legacy = connector(**{**base, **old})

    warning = legacy.deprecations()[0]
    shown = yaml.safe_load("\n".join(line[2:] for line in warning.splitlines() if line.startswith("  ")))
    config = {**base.get("config", {}), **shown.pop("config", {})}
    rewritten = connector(**{**base, "config": config}, **shown)

    assert rewritten.specs() == legacy.specs()
    assert rewritten.deprecations() == []


def test_project_without_connectors_directory_declares_none(tmp_path):
    write_agents(tmp_path)

    assert load(tmp_path) == ({}, [])


def test_loader_checks_agents_names_and_file_layout(tmp_path):
    write_agents(tmp_path)
    write_file(
        tmp_path / "connectors" / "hotline.yaml",
        """
        type: twilio
        connection: twilio-main
        config:
          phone_number: "+4930123456"
        triggers:
          - order-processor
        calls:
          - audit-logger
        """,
    )
    write_file(
        tmp_path / "connectors" / "results.yaml",
        """
        type: webhook
        name: hotline
        config:
          outbound_url: https://example.com/results
        results:
          - agent: missing-agent
            source: [unknown-source]
        environments:
          Production: {}
        """,
    )
    write_file(tmp_path / "connectors" / "legacy.yml", "type: cron")
    write_file(tmp_path / "connectors" / "nested" / "orders.yaml", "type: cron")
    write_file(tmp_path / "connectors" / "broken.yaml", "key: other\ntype: cron")

    connectors, errors = load(tmp_path)

    assert sorted(connectors) == ["hotline", "results"]
    assert errors == [
        "Failed to load connector: connectors/broken.yaml: 'key' comes from the file name and can't be set in the file",
        "connectors/legacy.yml: connector files must use the .yaml extension",
        "connectors/nested/orders.yaml: connector files must be directly inside connectors/",
        "connectors/hotline.yaml: agent 'order-processor' needs voice_config for phone calls",
        "connectors/hotline.yaml: agent 'audit-logger' needs voice_config for phone calls",
        "connectors/results.yaml (environment 'Production'): agent 'missing-agent' doesn't exist in agents/",
        "connectors/results.yaml (environment 'Production'): source 'unknown-source' of agent 'missing-agent' isn't a "
        "connector in connectors/",
        "connectors/results.yaml (environment 'Production'): connector name 'hotline' is also used by "
        "connectors/hotline.yaml",
    ]


@pytest.mark.parametrize(
    ("hold_audio", "error"),
    [
        ("assets/hold.mp3", None),
        ("assets/missing.wav", "'assets/missing.wav' doesn't exist in the project"),
        ("hold.mp3", "must be in one of the project folders: agents, tools, middleware, schemas, guardrails, hooks, "
                     "tests, connectors, assets"),
        ("assets/hold.ogg", "must be an MP3 or WAV file"),
    ],
    ids=["project-file", "missing", "outside-project-folders", "not-audio"],
)
def test_loader_checks_hold_audio_is_an_audio_file_of_the_project(tmp_path, hold_audio, error):
    write_agents(tmp_path)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "hold.mp3").write_bytes(b"ID3audio")
    (tmp_path / "hold.mp3").write_bytes(b"ID3audio")
    write_file(
        tmp_path / "connectors" / "hotline.yaml",
        f"""
        type: twilio
        connection: twilio-main
        config:
          phone_number: "+4930123456"
        triggers:
          - agent: phone-agent
            hold_audio_path: {hold_audio}
        """,
    )

    _, errors = load(tmp_path)

    assert errors == ([f"connectors/hotline.yaml: hold_audio_path {error}"] if error else [])


def test_loader_checks_that_sources_have_triggers_for_the_same_agent(tmp_path):
    write_agents(tmp_path)
    write_file(
        tmp_path / "connectors" / "orders.yaml",
        """
        type: webhook
        triggers: [order-processor]
        environments:
          Staging: {}
        """,
    )
    write_file(
        tmp_path / "connectors" / "nightly.yaml",
        """
        type: cron
        config:
          schedule: "0 2 * * *"
        triggers: [audit-logger]
        """,
    )
    write_file(
        tmp_path / "connectors" / "results.yaml",
        """
        type: webhook
        config:
          outbound_url: https://example.com/results
        results:
          - agent: order-processor
            source: [orders, nightly]
        environments:
          Staging: {}
          Production: {}
        """,
    )
    write_file(
        tmp_path / "connectors" / "notify.yaml",
        """
        type: webhook
        config:
          outbound_url: https://example.com/notify
        results:
          - agent: audit-logger
            source: [results]
        environments:
          Production: {}
        """,
    )
    # A connector may send the results of the runs it started itself.
    write_file(
        tmp_path / "connectors" / "support.yaml",
        """
        type: telegram
        connection: support-bot
        triggers: [order-processor]
        results:
          - agent: order-processor
            source: [support]
        """,
    )

    _connectors, errors = load(tmp_path)

    assert errors == [
        "connectors/notify.yaml (environment 'Production'): source 'results' has no trigger for agent 'audit-logger'",
        "connectors/results.yaml (environment 'Staging'): source 'nightly' has no trigger for agent 'order-processor'",
        "connectors/results.yaml (environment 'Production'): source 'orders' isn't deployed to this environment",
        "connectors/results.yaml (environment 'Production'): source 'nightly' has no trigger for agent 'order-processor'",
    ]


def test_loader_checks_action_names_and_agent_types_of_old_shape_files(tmp_path):
    write_agents(tmp_path)
    write_file(
        tmp_path / "agents" / "pipeline.yaml",
        """
        version: "1.0"
        name: pipeline
        description: Runs the order processor
        type: sequential
        agents:
          - order-processor
        """,
    )
    write_file(
        tmp_path / "connectors" / "notify.yaml",
        """
        type: webhook
        mode: outbound
        config:
          outbound_url: https://example.com/notify
        agents:
          - name: order-processor
            outbound: {usage: agent_tool, action_name: notify}
          - name: pipeline
            outbound: {usage: agent_tool, action_name: notify}
        """,
    )
    write_file(
        tmp_path / "connectors" / "notify-again.yaml",
        """
        type: webhook
        mode: outbound
        config:
          outbound_url: https://example.com/notify-again
        agents:
          - name: order-processor
            outbound: {usage: middleware, action_name: notify}
        environments:
          Production: {}
        """,
    )

    _connectors, errors = load(tmp_path)

    assert errors == [
        "connectors/notify.yaml: agent 'pipeline' is a sequential agent; usage agent_tool needs an llm agent",
        "connectors/notify.yaml: action 'notify' of agent 'order-processor' is also used by "
        "connectors/notify-again.yaml",
    ]


def test_loader_reports_a_source_that_skips_environments_the_results_reach(tmp_path):
    write_agents(tmp_path)
    write_file(
        tmp_path / "connectors" / "orders.yaml",
        """
        type: webhook
        triggers: [order-processor]
        environments:
          Staging: {}
        """,
    )
    write_file(
        tmp_path / "connectors" / "results.yaml",
        """
        type: webhook
        config:
          outbound_url: https://example.com/results
        results:
          - agent: order-processor
            source: [orders]
        """,
    )

    _connectors, errors = load(tmp_path)

    assert errors == [
        "connectors/results.yaml: source 'orders' is only deployed to Staging; list the same environments in this file",
    ]


def test_loader_reports_a_source_missing_from_dev_environments(tmp_path):
    write_agents(tmp_path)
    write_file(
        tmp_path / "connectors" / "orders.yaml",
        """
        type: webhook
        triggers: [order-processor]
        environments:
          Staging: {}
        """,
    )
    write_file(
        tmp_path / "connectors" / "results.yaml",
        """
        type: webhook
        config:
          outbound_url: https://example.com/results
        results:
          - agent: order-processor
            source: [orders]
        environments:
          Staging: {}
        dev: {}
        """,
    )

    _connectors, errors = load(tmp_path)

    assert errors == ["connectors/results.yaml (dev): source 'orders' isn't deployed to this environment"]


def test_connector_names_may_repeat_across_separate_environments(tmp_path):
    write_agents(tmp_path)
    for key, environment in (("orders-staging", "Staging"), ("orders-production", "Production")):
        write_file(
            tmp_path / "connectors" / f"{key}.yaml",
            f"""
            type: cron
            name: Nightly orders
            config:
              schedule: "0 2 * * *"
            triggers: [order-processor]
            environments:
              {environment}: {{}}
            """,
        )

    connectors, errors = load(tmp_path)

    assert errors == []
    assert sorted(connectors) == ["orders-production", "orders-staging"]


def test_lint_lists_connectors_and_reports_errors(tmp_path, capsys):
    write_agents(tmp_path)
    write_file(
        tmp_path / "connectors" / "order-events.yaml",
        """
        type: kafka
        connection: orders-kafka
        config:
          topic: orders
        triggers: [order-processor, audit-logger]
        results: [audit-logger]
        environments:
          Staging: {}
          Production: {}
        """,
    )

    assert cli._run_lint(project_root=str(tmp_path)) is True
    output = capsys.readouterr().out
    assert "1 connector(s) loaded" in output
    assert "3 agent(s) loaded" in output
    assert (
        "order-events: kafka → triggers: audit-logger, order-processor; results: audit-logger [Staging, Production]"
        in output
    )

    assert cli._run_lint(quiet=True, project_root=str(tmp_path)) is True
    assert (
        "Lint passed: 3 agent(s) validated (audit-logger, order-processor, phone-agent), 1 connector(s)"
        in capsys.readouterr().out
    )

    write_file(tmp_path / "connectors" / "nightly.yaml", "type: cron\nconfig: {schedule: '0 2 * * *'}\ntriggers: [missing-agent]")

    assert cli._run_lint(quiet=True, project_root=str(tmp_path)) is False
    assert "connectors/nightly.yaml: agent 'missing-agent' doesn't exist in agents/" in capsys.readouterr().err


def test_lint_warns_about_deprecated_connector_settings(tmp_path, capsys):
    write_agents(tmp_path)
    write_file(
        tmp_path / "connectors" / "order-events.yaml",
        """
        type: kafka
        connection: orders-kafka
        bridge: vpc
        config:
          topic: orders
        triggers: [order-processor]
        """,
    )
    write_file(
        tmp_path / "connectors" / "nightly.yaml",
        """
        type: cron
        config:
          schedule: "0 2 * * *"
        agents: [audit-logger]
        """,
    )

    assert cli._run_lint(quiet=True, project_root=str(tmp_path)) is True
    output = capsys.readouterr().out
    assert "connectors/order-events.yaml: bridge is deprecated for kafka connectors" in output
    assert "connectors/nightly.yaml: mode and agents are deprecated" in output


def test_lint_warns_about_watched_agents_missing_from_agents(tmp_path, capsys):
    write_agents(tmp_path)
    write_file(
        tmp_path / "connectors" / "ops-watch.yaml",
        """
        type: connic
        connection: ops-watch
        triggers:
          - audit-logger
          - agent: order-processor
            watched_agents: [audit-logger, audit-loger, "${WATCHED_AGENT}"]
        """,
    )

    assert cli._run_lint(quiet=True, project_root=str(tmp_path)) is True
    output = capsys.readouterr().out
    assert (
        "connectors/ops-watch.yaml: watched agent 'audit-loger' of agent 'order-processor' doesn't exist in agents/, "
        "so it never starts the trigger" in output
    )
    assert "'audit-logger' of agent" not in output and "WATCHED_AGENT" not in output
