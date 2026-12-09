"""Tests for the connic.bridge SDK helper."""
from connic.bridge import bridge_host


def test_bridge_host_concatenates_target_and_bridge_id():
    assert bridge_host("abc123", "postgres-primary") == "postgres-primary.cnc-bridge-abc123"
