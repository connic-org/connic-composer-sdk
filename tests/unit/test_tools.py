"""
Predefined tools are stubs at import time; the runtime injects real implementations.

These tests document the developer-facing contract: calling a stub outside the CLI
or deployment yields a clear RuntimeError so agent code fails fast during local edits.
"""
import asyncio

import pytest

from connic import tools


@pytest.mark.parametrize(
    "alias, canonical, args, kwargs, expected_args",
    [
        (
            "query_knowledge",
            "retrieval_query",
            ("refund policy",),
            {
                "namespace": "policies",
                "min_score": 0.5,
                "max_results": 7,
                "metadata_filter": {"status": "active"},
            },
            ("refund policy", "policies", 0.5, 7, {"status": "active"}),
        ),
        (
            "store_knowledge",
            "retrieval_store",
            ("Refunds are available for 30 days.",),
            {
                "entry_id": "refund-policy",
                "namespace": "policies",
                "metadata": {"owner": "support"},
            },
            (
                "Refunds are available for 30 days.",
                "refund-policy",
                "policies",
                {"owner": "support"},
            ),
        ),
        (
            "delete_knowledge",
            "retrieval_delete",
            (),
            {
                "entry_id": "refund-policy",
                "namespace": "policies",
                "metadata_filter": {"status": "stale"},
            },
            ("refund-policy", "policies", {"status": "stale"}),
        ),
        (
            "kb_list_namespaces",
            "retrieval_list_namespaces",
            (),
            {"parent": "policies", "depth": 0},
            ("policies", 0),
        ),
    ],
)
def test_legacy_retrieval_aliases_forward_to_canonical_tools(
    monkeypatch,
    alias,
    canonical,
    args,
    kwargs,
    expected_args,
):
    calls = []
    response = object()

    async def canonical_tool(*received_args, **received_kwargs):
        calls.append((received_args, received_kwargs))
        return response

    monkeypatch.setattr(tools, canonical, canonical_tool)

    result = asyncio.run(getattr(tools, alias)(*args, **kwargs))

    assert result is response
    assert calls == [(expected_args, {})]
