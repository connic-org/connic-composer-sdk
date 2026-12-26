"""
Predefined tools for use in custom tools.

These are placeholder functions that get auto-injected with real implementations
when running via `connic test` or after deployment.

Usage in custom tools:
    from connic.tools import trigger_agent, retrieval_query, db_find

    async def my_custom_tool(input: str) -> dict:
        # Call another agent
        result = await trigger_agent(
            agent_name="summarizer",
            payload={"text": input}
        )
        return {"summary": result["response"]}
"""
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional, Union


async def trigger_agent(
    agent_name: str,
    payload: Union[Dict[str, Any], List[Any], str],
    wait_for_response: bool = True,
    timeout_seconds: int | None = None,
    cancel_on_timeout: bool = False,
) -> dict:
    """
    Trigger another agent within the same project/environment.

    Args:
        agent_name: Name of the agent to trigger
        payload: The data to send to the agent. Pass a dict or list for
                 structured data, or a string for plain text or JSON-encoded data.
        wait_for_response: Wait for the triggered run to finish. If False, return its ID immediately.
        timeout_seconds: Maximum wait in seconds, including queue time. Defaults to the
            time left in the calling run. Set a shorter wait to handle a timeout.
        cancel_on_timeout: Request cancellation of the triggered run if the wait expires.
            Defaults to False. Ignored when wait_for_response is False.

    Returns:
        A dict with 'run_id' and, when waiting, 'status' and any 'response' or 'error'.
        If the wait expires, 'status' is 'timeout'. With cancel_on_timeout=True,
        'cancel_status' reports the outcome of the cancellation request.

    Example:
        result = await trigger_agent(
            agent_name="summarizer",
            payload={"text": "Long document to summarize..."},
            wait_for_response=True
        )
        summary = result["response"]
    """
    raise RuntimeError(
        "trigger_agent will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def trigger_agent_at(
    agent_name: str,
    payload: Union[Dict[str, Any], List[Any], str],
    delay: Optional[Dict[str, float]] = None,
    unix_timestamp: Optional[float] = None,
) -> dict:
    """
    Schedule another agent to be triggered at a specific time in the future.

    Exactly one of ``delay`` or ``unix_timestamp`` must be provided.

    Args:
        agent_name: Name of the agent to trigger
        payload: The data to send to the agent. Pass a dict or list for
                 structured data, or a string for plain text or JSON-encoded data.
        delay: Relative time offset as a dict with keys d (days), h (hours),
               m (minutes), s (seconds). At least one key is required.
               Example: {"h": 2, "m": 30} triggers in 2 hours and 30 minutes.
        unix_timestamp: Absolute Unix timestamp (seconds since epoch) for
                        when to trigger the agent.

    Returns:
        dict with 'run_id', 'scheduled_at' (ISO 8601 UTC), and 'status'

    Example:
        result = await trigger_agent_at(
            agent_name="report-generator",
            payload={"report_type": "daily"},
            delay={"h": 2, "m": 30}
        )
    """
    raise RuntimeError(
        "trigger_agent_at will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def send_connector(
    action_name: str,
    payload: Dict[str, Any],
    idempotency_key: Optional[str] = None,
) -> dict:
    """
    Queue a configured middleware outbound connector call.

    Deprecated: keeps working until April 30, 2027. Use ``connector(key).<tool>()`` instead.

    Args:
        action_name: The configured call name for the middleware outbound connector.
        payload: Connector-owned payload fields.
        idempotency_key: Optional key for safely retrying the same connector call.

    Returns:
        Delivery queue status and the connector run ID.
    """
    raise RuntimeError(
        "send_connector will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


class _ConnectorTools:
    def __getattr__(self, tool: str):
        if tool.startswith("_"):
            raise AttributeError(tool)

        async def call(**params: Any) -> Any:
            raise RuntimeError(
                "connector will be auto-injected when testing using the connic CLI or deploying. "
                "Run 'connic test' to test your agents with predefined tools."
            )

        return call


def connector(key: str) -> Any:
    """
    Call the tools of a connector in the run's environment.

    Any tool of the connector's type works, whether or not an agent lists it.

    Args:
        key: The connector's key: the file name of connectors/<key>.yaml, or the key set in the dashboard.

    Returns:
        An object whose attributes are the connector's tools. Await them with the tool's parameters.

    Example:
        chat = await connector("support-bot").get_chat(chat_id="-1001234567890")
    """
    return _ConnectorTools()


async def record_cost(
    source: str,
    amount: Union[Decimal, int, float, str],
    currency: str,
    description: Optional[str] = None,
    quantity: Union[Decimal, int, float, str, None] = None,
    unit: Optional[str] = None,
    external_id: Optional[str] = None,
) -> dict:
    """
    Record a cost from outside connic on the current run, such as a translation or OCR service.

    The cost shows on the run and counts in its cost, in Budgets, spend alerts and limits, and
    dashboards. connic never bills it. Call it from tools or middleware.

    Args:
        source: Where the cost comes from, for example "translation" or "ocr".
        amount: The amount, at most 12 decimal places. Pass a string or Decimal for exact values.
        currency: "EUR" or "USD".
        description: Short note on what the cost is for, at most 200 characters.
        quantity: How much was used, for example translated characters.
        unit: Unit of quantity, for example "characters" or "pages".
        external_id: Your identifier for the cost, such as the provider's ID. Recording the same
            external_id on the run again replaces the item instead of adding another one.

    Returns:
        The recorded cost item.

    Example:
        await record_cost("ocr", "0.0015", "USD", description="Invoice scan", quantity=1, unit="pages")
    """
    raise RuntimeError(
        "record_cost will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def retrieval_query(
    query: str,
    namespace: Optional[str] = None,
    min_score: float = 0.3,
    max_results: int = 3,
    metadata_filter: Optional[Dict[str, Any]] = None,
    share_links: bool = False,
) -> Dict[str, Any]:
    """
    Query managed semantic retrieval for relevant information.

    This tool searches the environment's retrieval index and returns the most
    relevant text chunks based on semantic similarity to your query.

    Args:
        query: The search query - describe what information you're looking for.
               Be specific and descriptive for better results.
        namespace: Optional namespace to filter results. Use this to search
                   only within a specific content category (e.g., "policies",
                   "products", "faq"). If not provided, searches all namespaces.
        min_score: Minimum similarity score threshold (default: 0.3).
                   Only results with score >= min_score are returned.
                   Range is 0.0 to 1.0 where 1.0 is a perfect match.
        max_results: Maximum number of results to return (default: 3).
        metadata_filter: Optional MongoDB-style filter applied to entry
                   metadata. Shorthand `{"field": value}` is equality; use
                   operators for anything else.

                   Supported operators (same set as db_find):
                     $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $exists,
                     $regex, $contains, $elemMatch, $and, $or, $nor, $not.
                   Dot-notation works for nested keys.

                   Examples:
                     {"product_id": "X"}
                     {"status": {"$in": ["active", "pending"]}}
                     {"run_id": {"$ne": current_run_id}}
        share_links: Add file_url, a link anyone can open, to results whose
                   file is kept in project files, e.g. to cite a source.

    Returns:
        A dictionary containing:
        - results: List of matching chunks, each with:
            - content: The text content of the chunk
            - entry_id: The ID of the source entry
            - namespace: The namespace (if any)
            - file_path: Path of the entry's file in project files, if it was kept
            - file_url, file_url_expires_at: Share link to that file, with share_links
            - score: Similarity score (higher is better, max 1.0)
            - metadata: The entry's metadata dict
        - error: Present on timeout; results is then an empty list

    Example:
        result = await retrieval_query("What is the refund policy?")
        for chunk in result["results"]:
            print(f"[{chunk['score']:.2f}] {chunk['content'][:100]}...")
    """
    raise RuntimeError(
        "retrieval_query will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def retrieval_store(
    content: Optional[str] = None,
    entry_id: Optional[str] = None,
    namespace: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    file_path: Optional[str] = None,
    keep_file: bool = True,
) -> Dict[str, Any]:
    """
    Store content for managed semantic retrieval.

    Use this tool to save important information, facts, or content that
    should be remembered and searchable later. The content is automatically
    chunked (if long) and embedded for semantic search. Pass either content
    or file_path.

    Args:
        content: The text content to store. This can be any length - long
                 content is automatically split into searchable chunks.
        entry_id: Optional custom identifier for this entry. If not provided,
                  a random UUID is generated (the file name for file_path).
                  Use this to update existing entries by providing the same
                  entry_id within the same namespace.
        namespace: Optional namespace for organization. Use namespaces to
                   categorize content (e.g., "user_preferences", "meeting_notes").
        metadata: Optional dictionary of additional metadata to store.
        file_path: Path of a file in project files to import instead of content,
                   such as a file saved with web_browser_download. Up to 100 MiB.
        keep_file: With file_path, also keep the file under retrieval/ in project
                   files so search results can link to it (default True).
    
    Returns:
        A dictionary containing:
        - entry_id: Identifier for this retrieval entry
        - chunk_count: Number of chunks the content was split into
        - success: True if stored successfully
    
    Example:
        result = await retrieval_store(
            content="The user prefers dark mode.",
            entry_id="user-prefs",
            namespace="preferences"
        )
    """
    raise RuntimeError(
        "retrieval_store will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def retrieval_delete(
    entry_id: Optional[str] = None,
    namespace: Optional[str] = None,
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Delete content from managed semantic retrieval.

    Two deletion modes are supported:

    1. By entry_id (optionally scoped to a namespace) — deletes one entry.
    2. By namespace + optional metadata_filter — bulk-deletes every entry
       within the namespace (and its sub-namespaces) matching the filter.
       Without a filter, the entire namespace subtree is deleted.

    Args:
        entry_id: ID of a single entry to delete. Omit when bulk-deleting by
                  namespace/metadata_filter.
        namespace: Namespace to scope the deletion. Required when using
                   metadata_filter; optional with entry_id. Sub-namespaces are
                   always included.
        metadata_filter: MongoDB-style filter applied to entry metadata. Only
                   entries matching the filter are deleted. Requires
                   `namespace`.

                   Supported operators (same set as db_find):
                     $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $exists,
                     $regex, $contains, $elemMatch, $and, $or, $nor, $not.
                   Dot-notation works for nested keys.

    Returns:
        A dictionary containing:
        - ok: True if deletion was successful
        - deleted_chunks: Number of underlying chunks deleted

    Example:
        # Delete one entry
        await retrieval_delete(entry_id="outdated-info", namespace="products")

        # Orphan cleanup: keep current run's writes, delete the rest in scope
        await retrieval_delete(
            namespace="confluence",
            metadata_filter={
                "root_page_id": page_id,
                "run_id": {"$ne": current_run_id},
            },
        )

        # Wipe an entire namespace subtree
        await retrieval_delete(namespace="meetings")
    """
    raise RuntimeError(
        "retrieval_delete will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def retrieval_list_namespaces(
    parent: Optional[str] = None,
    depth: int = 1,
) -> Dict[str, Any]:
    """
    List retrieval namespaces to discover how content is organized.

    Namespaces are hierarchical, separated by dots (e.g. "policies.hr.leave").
    Use this tool to explore the namespace hierarchy before searching.
    Call without arguments to see top-level namespaces, then drill down
    into specific namespaces to see their sub-namespaces.

    Args:
        parent: Optional parent namespace to list children of.
                e.g. "policies" returns "policies.hr", "policies.legal", etc.
                If not provided, lists top-level namespaces.
        depth: How many levels deep to list (default: 1, max: 10).
               1 = direct children only, 0 = all descendants.

    Returns:
        When parent is not provided:
            A list of namespace objects, each with:
            - name: Full namespace path
            - entry_count: Number of entries directly in this namespace
            - total_entry_count: Entries in this namespace and all sub-namespaces
            - has_children: Whether sub-namespaces exist

        When parent is provided:
            A dictionary with:
            - parent: Info about the parent namespace
            - namespaces: List of child namespace objects

    Example:
        # List top-level namespaces
        result = await retrieval_list_namespaces()

        # Drill into a specific namespace
        result = await retrieval_list_namespaces(parent="policies")
    """
    raise RuntimeError(
        "retrieval_list_namespaces will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def query_knowledge(
    query: str,
    namespace: Optional[str] = None,
    min_score: float = 0.3,
    max_results: int = 3,
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return await retrieval_query(query, namespace, min_score, max_results, metadata_filter)


async def store_knowledge(
    content: str,
    entry_id: Optional[str] = None,
    namespace: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return await retrieval_store(content, entry_id, namespace, metadata)


async def delete_knowledge(
    entry_id: Optional[str] = None,
    namespace: Optional[str] = None,
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return await retrieval_delete(entry_id, namespace, metadata_filter)


async def kb_list_namespaces(
    parent: Optional[str] = None,
    depth: int = 1,
) -> Dict[str, Any]:
    return await retrieval_list_namespaces(parent, depth)


async def web_search(
    query: str,
    max_results: int = 5,
    country: Optional[str] = None,
    include_news: bool = False,
) -> Dict[str, Any]:
    """
    Search the web for real-time information.
    
    This is a managed service - no configuration required.
    Successful searches are billed at your plan's web tool pricing.
    
    Args:
        query: The search query
        max_results: Number of results to return (default: 5, max: 10)
        country: ISO 3166-1 alpha-2 country code for geo-targeted results
                 (e.g. "DE", "US", "FR"). If not set, defaults to global results.
        include_news: Also search recent news articles (default: False).
                      News results are merged into the results list.
    
    Returns:
        A dictionary containing:
        - results: List of search results, each with:
            - title: Page title
            - url: Page URL
            - content: Snippet of page content
    
    Example:
        result = await web_search("latest news on AI regulations")
        for r in result["results"]:
            print(f"- {r['title']}: {r['url']}")
    """
    raise RuntimeError(
        "web_search will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_read_page(
    url: str,
    follow_redirects: bool = True,
) -> Dict[str, Any]:
    """
    Fetch a web page and return its content as markdown.

    This is a managed service - no configuration required.
    Extracted pages are billed at your plan's web tool pricing,
    including each extracted PDF page.

    Args:
        url: The URL of the page to fetch
        follow_redirects: When True (default), follow redirects and read the
            final page. Set to False to return an error with the redirect
            target in the `redirect_url` field instead.

    Returns:
        A dictionary containing:
        - markdown: The page content as markdown
        - url: The URL that was fetched
        - error: Present when the fetch failed or the URL redirected
        - redirect_url: When the URL redirected, the target URL

    Example:
        result = await web_read_page("https://example.com/article")
        print(result["markdown"])
    """
    raise RuntimeError(
        "web_read_page will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )



async def web_browser_download(
    target: str, include_content: bool, save_to: Optional[str] = None,
) -> Union[Dict[str, Any], List[Any]]:
    """Click a download link or button and return its file. Maximum size: 25 MiB, or 100 MiB with save_to.

    Args:
        target: Download link or button reference from the latest snapshot.
        include_content: Attach the file for the agent to read. False returns
            only download_id and file metadata.
        save_to: Also store the file in project files at this path. A path
            ending in "/" is a folder and keeps the downloaded file name.

    Returns:
        Metadata containing download_id, name and mime_type, plus a file attachment
        when include_content is true, and saved_path when save_to is set.
        Pass download_id to web_browser_upload in the same session to upload it.
        Files remain in the browser until the session closes. Browser cookies
        apply to the download.
    """

    raise RuntimeError(
        "web_browser_download will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_console() -> Dict[str, Any]:
    """Read recent console messages and JavaScript errors from the browser.

    Returns:
        status, url, console_messages with type and text (the 50 most recent),
        and page_errors with text, line and column (the 20 most recent).
        Entries accumulate while the browser is open, newest last.
        console_truncated means older entries or long text were cut off.
    """

    raise RuntimeError(
        "web_browser_console will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_pdf(include_content: bool, save_to: Optional[str] = None) -> Union[Dict[str, Any], List[Any]]:
    """Save the current page as a PDF. Maximum size: 25 MiB, or 100 MiB with save_to.

    Args:
        include_content: Attach the PDF for the agent to read. False returns
            only download_id and file metadata.
        save_to: Also store the PDF in project files at this path. A path
            ending in "/" is a folder and keeps the name page.pdf.

    Returns:
        Metadata containing download_id, name and mime_type, plus a PDF attachment
        when include_content is true, and saved_path when save_to is set. Pass
        download_id to web_browser_upload in the same session to upload it. The
        PDF remains in the browser until the session closes.
    """

    raise RuntimeError(
        "web_browser_pdf will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_upload(
    target: str, download_id: Optional[str] = None, path: Optional[str] = None,
) -> Dict[str, Any]:
    """Select a file in a browser upload field. Pass exactly one of download_id or path.

    Args:
        target: File input reference such as e11 or @e11 from the latest snapshot.
        download_id: ID returned by web_browser_download or web_browser_pdf in this session.
        path: Path of a file in project files, up to 100 MiB.

    Returns:
        Updated page after selecting the file. Submit the form separately if
        needed. Downloaded files remain available until the session closes.
    """

    raise RuntimeError(
        "web_browser_upload will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_dialog(
    action: Literal["accept", "dismiss"],
    text: Optional[str] = None,
) -> Dict[str, Any]:
    """Respond to a pending JavaScript alert, confirm or prompt dialog.

    Args:
        action: accept or dismiss.
        text: Optional response when accepting a prompt. Omit for dismiss.

    Returns:
        Current page and any remaining dialog. Dialog details are included in
        browser observations when a JavaScript dialog blocks the page.
    """

    raise RuntimeError(
        "web_browser_dialog will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_eval(
    script: Optional[str] = None,
    include_snapshot: bool = False,
    script_path: Optional[str] = None,
    save_to: Optional[str] = None,
) -> Dict[str, Any]:
    """Run JavaScript in the current page and return its result. Pass exactly one of script or script_path.

    Args:
        script: JavaScript expression of up to 16384 characters, evaluated in the
            active tab. The value of the last expression is returned and promises
            are awaited. Wrap statements that use return or await in an async
            function, such as (async () => { ... })().
        include_snapshot: Wait for the page to settle and return a fresh
            snapshot as well. Leave false when only the result is needed.
        script_path: Path of a JavaScript file in project files, up to 8 MiB,
            evaluated like script. Use it for longer scripts.
        save_to: Store the full result, up to 100 MiB, in project files at this
            path instead of returning it. Strings are saved as text, other values
            as JSON. A path ending in "/" is a folder and keeps the name
            result.txt or result.json.

    Returns:
        status, result and url, plus a snapshot when include_snapshot is true.
        result is the expression's value as JSON, so return plain data rather
        than DOM nodes. Results over 32000 characters set result_truncated and
        are cut off, with non-string values returned as JSON text; use save_to
        to keep them whole. With save_to, saved_path and size replace result.
        Script errors return error_code script_error with the error message.
    """

    raise RuntimeError(
        "web_browser_eval will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_network(
    action: Literal["start", "list", "get", "stop"],
    filter: Optional[str] = None,
    request_id: Optional[str] = None,
    save_to: Optional[str] = None,
    include_credentials: bool = False,
) -> Dict[str, Any]:
    """Record the browser's network traffic and read the requests the page makes and their responses.

    Start recording before the page loads the data you need, such as before
    navigating or clicking. Recording continues across tool calls until stop
    or until the browser closes. Authorization, Cookie, Set-Cookie and
    Proxy-Authorization header values are replaced with [redacted] in
    everything returned or saved, unless include_credentials is set.
    Request and response bodies are not redacted.

    Args:
        action: start, list, get or stop. start begins recording and clears
            earlier requests. list returns recorded requests. get returns one
            request with its response body. stop ends recording.
        filter: URL substring that limits list, such as /api/.
        request_id: Request id from list, required for get.
        save_to: For get, store the full response body in project files at this
            path. For stop, store the recording as a HAR file. A path ending in
            "/" is a folder and keeps the name response.json (or the matching
            extension) or network.har.
        include_credentials: For get without save_to, return Authorization,
            Cookie, Set-Cookie and Proxy-Authorization values unredacted. For
            custom code that must send its own authenticated requests. Never
            return these values to the model or store them; connic does not
            redact them in this mode.

    Returns:
        status and url, plus:
        list: requests with id, method, url, status, type and size (from
        Content-Length when sent), newest last, and request_count.
        requests_truncated means only the most recent requests that fit in
        32000 characters are listed; narrow them with filter.
        get: request with method, url, status, mime_type, request_headers,
        response_headers, post_data and body. Bodies over 32000 characters are
        cut off and set body_truncated. body is null when the browser no longer
        holds it, such as after navigating away, or for binary responses.
        stop: request_count. The HAR keeps text response bodies up to 2 MB each.
        With save_to, saved_path and size are returned instead of the body.
    """

    raise RuntimeError(
        "web_browser_network will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_tabs(
    action: Literal["list", "new", "switch", "close"] = "list",
    tab_id: Optional[str] = None,
    url: Optional[str] = None,
) -> Dict[str, Any]:
    """List, open, switch or close tabs and popups within a browser session.

    Args:
        action: list, new, switch or close. List tabs to find a newly opened popup.
        tab_id: Stable tab ID from the returned tabs list, required for switch
            and close. Omit for list and new.
        url: Public HTTP or HTTPS URL for new; omit to open a blank tab.

    Returns:
        Tabs with tab_id, title, URL and active status, plus the current page.
        Switching tabs refreshes element references.
    """

    raise RuntimeError(
        "web_browser_tabs will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )

async def web_browser_open(url: str, country: str = "EU", timezone: Optional[str] = None) -> Dict[str, Any]:
    """Open the current run's browser and navigate to a URL.

    If the browser is already open, return "Browser already open" without navigating.
    Use web_browser_tabs to open another page in the same browser.
    With session.browser enabled, runs in the same connic session reuse saved
    cookies and local storage. While another run of that session saves the
    profile, this browser opens read-only: its changes, including new logins,
    are not saved.

    Args:
        url: Public HTTP or HTTPS URL to open.
        country: ISO 3166-1 alpha-2 country code the browser browses from,
            such as DE or US, or EU for a location in the EU. Applies when the
            browser opens. If no page loads from that country, the browser
            reopens from the EU, then without a location.
        timezone: IANA timezone that pages use for dates and times, such as
            Europe/Berlin or America/Chicago. Defaults to the main timezone of
            country, and to Europe/Berlin for EU. Applies to every page and tab
            until the browser closes.

    Returns:
        status, url, the country the browser browses from (null without a
        location), the timezone pages use (null if it could not be set) and a
        snapshot containing page text and element references, plus
        profile_mode (write or read_only) when a saved profile is used.
        Further browser tools use this browser automatically.
        An already open browser returns only status and a message.
    """

    raise RuntimeError(
        "web_browser_open will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_observe(
    interactive_only: bool = False,
    selector: Optional[str] = None,
    include_urls: bool = False,
) -> Dict[str, Any]:
    """Read the current browser page and refresh its element references.

    Args:
        interactive_only: Include only buttons, links, inputs and other
            elements the agent can act on.
        selector: CSS selector, such as main or form, that limits the
            snapshot to one region of the page.
        include_urls: Include the URL of each link.

    Returns:
        status, url and a snapshot containing page text and current
        element references. Use the latest references when acting on the page.
        Snapshots are cut off at 32000 characters; narrow long pages with
        interactive_only or selector.
    """

    raise RuntimeError(
        "web_browser_observe will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_act(
    action: Literal[
        "click", "double_click", "hover", "fill", "type", "select", "check", "uncheck", "press", "keydown", "keyup",
        "scroll", "scroll_into_view", "navigate", "back", "forward", "reload",
        "wait", "wait_for_text", "wait_for_url", "wait_for_selector", "wait_for_network_idle",
    ],
    target: Optional[str] = None,
    value: Optional[str] = None,
) -> Dict[str, Any]:
    """Perform one browser action and return the resulting page snapshot.

    Args:
        action: click, double_click, hover, fill, type, select, check, uncheck,
            press, keydown, keyup, scroll, scroll_into_view, navigate, back,
            forward, reload, wait, wait_for_text, wait_for_url, wait_for_selector
            or wait_for_network_idle.
        target: Element reference such as e11 or @e11 from the latest snapshot
            for click, double_click, hover, fill, select, check, uncheck or
            scroll_into_view; optional for type, press, keydown or keyup. Omit
            target to type into the currently focused field. Do not invent
            references.
        value: Text for fill (replace) or type (insert), option value for select,
            key such as Enter for press or Shift for keydown/keyup, direction (up/down/left/right) for scroll, or URL for navigate.
            For wait, milliseconds from 100 to 10000, with no target.
            For wait_for_text, text to appear on the page; for wait_for_url, a URL
            or pattern such as **/dashboard; for wait_for_selector, a CSS selector.
            These waits give up after 10 seconds.
            Omit for click, double_click, hover, check, uncheck, scroll_into_view,
            back, forward, reload and wait_for_network_idle. keydown holds a key until keyup.

    Returns:
        status, url and a fresh snapshot, including after a blocked
        action. Disabled targets return an error without clicking or typing.
        Use wait or a wait_for action when the page is loading instead of repeating the previous action.
        action_completed means the action ran even if observing the page failed.
        If the outcome is unknown, observe before deciding whether to act again.
    """

    raise RuntimeError(
        "web_browser_act will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_read() -> Dict[str, Any]:
    """Read the current page's content as Markdown.

    Uses the page as rendered in this browser, including content behind a login.

    Returns:
        status, url and content. Content over 32000 characters is cut off and
        sets content_truncated. Use web_browser_observe for element references.
    """

    raise RuntimeError(
        "web_browser_read will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_close() -> Dict[str, Any]:
    """Close the current run's browser.

    Returns:
        Closed status, or an error if close was not confirmed.
    """

    raise RuntimeError(
        "web_browser_close will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_screenshot(full_page: bool = False) -> Union[Dict[str, Any], List[Any]]:
    """Capture the visible browser viewport and return an image the model can see.

    Args:
        full_page: Capture the whole scrollable page instead of the visible
            viewport. Full-page images cannot be used for mouse coordinates,
            and very long pages can exceed the 10 MB image limit.

    Returns:
        Page metadata and a PNG image attachment. width and height are image
        pixels; viewport_width and viewport_height are CSS pixels. For mouse
        coordinates, multiply image x by viewport_width / width and image y by
        viewport_height / height, rounding to integers. Coordinates start at the
        top-left of the visible viewport. Capture again after scrolling or navigation.
    """

    raise RuntimeError(
        "web_browser_screenshot will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def web_browser_mouse(
    action: Literal["move", "click", "double_click", "down", "up", "drag", "scroll"],
    x: Optional[int] = None,
    y: Optional[int] = None,
    to_x: Optional[int] = None,
    to_y: Optional[int] = None,
    button: Literal["left", "middle", "right"] = "left",
    delta_x: int = 0,
    delta_y: int = 0,
    modifiers: Optional[List[Literal["Alt", "Control", "Meta", "Shift"]]] = None,
) -> Dict[str, Any]:
    """Control the browser mouse using visible viewport coordinates.

    Args:
        action: move, click, double_click, down, up, drag or scroll.
        x: Horizontal CSS pixel coordinate for move, click, drag or scroll; optional
            for down or up. Use dimensions from the latest screenshot to
            convert image pixels to CSS pixels.
        y: Vertical CSS pixel coordinate, provided together with x.
        to_x: Destination horizontal CSS pixel coordinate for drag.
        to_y: Destination vertical CSS pixel coordinate for drag.
        button: Mouse button for click, down, up or drag.
        delta_x: Horizontal scroll distance in CSS pixels; positive scrolls right.
        delta_y: Vertical scroll distance in CSS pixels; positive scrolls down.
        modifiers: Alt, Control, Meta or Shift held for click, double_click, drag
            or scroll. These apply to this operation only.

    Returns:
        status, url and an updated text snapshot. Use screenshot to
        see visual changes. If the outcome is unknown, observe or screenshot
        before deciding whether another action is needed.
    """

    raise RuntimeError(
        "web_browser_mouse will be auto-injected when running via connic CLI or after deployment. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def db_find(
    collection: str,
    filter: Optional[Dict[str, Any]] = None,
    sort: Optional[Dict[str, int]] = None,
    limit: int = 100,
    skip: int = 0,
    fields: Optional[List[str]] = None,
    distinct: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Query documents from a database collection using JSON filters.

    Args:
        collection: Name of the collection to query.
        filter: JSON filter dict. Supports $eq, $ne, $gt, $gte, $lt, $lte,
                $in, $nin, $and, $or, $not, $exists, $contains, $regex, $near.
        sort: Sort dict. 1 = ascending, -1 = descending. e.g. {"created_at": -1}
        limit: Max documents to return (default 100, max 1000).
        skip: Documents to skip for pagination.
        fields: Field paths to include. Omit for full documents.
        distinct: If set, return unique values for this field.

    Returns:
        {"documents": [...], "count": N}  or  {"values": [...], "count": N} when distinct is set

    Example:
        result = await db_find("orders", filter={"status": "active"}, sort={"created_at": -1})
    """
    raise RuntimeError(
        "db_find will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def db_insert(
    collection: str,
    documents: Union[Dict[str, Any], List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    Insert one or more documents into a database collection.

    Collections are created automatically if they don't exist yet.

    Args:
        collection: Collection name (lowercase, letters/digits/underscores).
        documents: A single document dict or a list of document dicts.

    Returns:
        {"inserted": [...], "inserted_count": N}

    Example:
        result = await db_insert("orders", {"product": "Widget", "qty": 5, "status": "pending"})
    """
    raise RuntimeError(
        "db_insert will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def db_update(
    collection: str,
    filter: Dict[str, Any],
    update: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Update documents matching a filter in a database collection.

    The update dict is merged into each matching document (partial update).

    Args:
        collection: Collection name.
        filter: JSON filter dict to select documents to update.
        update: Fields to set or overwrite in matching documents.

    Returns:
        {"updated_ids": [...], "updated_count": N}

    Example:
        result = await db_update("orders", {"order_id": "ORD-001"}, {"status": "shipped"})
    """
    raise RuntimeError(
        "db_update will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def db_upsert(
    collection: str,
    filter: Optional[Dict[str, Any]] = None,
    update: Optional[Dict[str, Any]] = None,
    insert_only: Optional[Dict[str, Any]] = None,
    items: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Update the first document matching ``filter``, or insert a new one if no
    document matches. Pass ``items`` instead to upsert up to 500 documents in
    one call.

    The inserted document is built from (later wins): top-level equality keys
    of ``filter``, then ``update``, then ``insert_only``. Operator constructs
    in ``filter`` (``{"$gt": ...}``, ``$and``/``$or``, dot-notation keys) are
    NOT auto-extracted — put anything else that should land on a newly inserted
    document in ``insert_only``.

    Args:
        collection: Collection name. Auto-created on first write.
        filter: Non-empty JSON filter identifying the target row.
        update: Fields applied on both branches (partial merge; ``None`` removes
                a field on the update path). Cannot be empty.
        insert_only: Optional fields written ONLY when a new document is
                     inserted; ignored on the update path.
        items: Optional list of up to 500 ``{"filter", "update", "insert_only"}``
               objects, used instead of the three arguments above. All items
               are written together: if one is invalid, none is written.

    Returns:
        {"upserted_id": "<uuid>", "operation": "inserted" | "updated"}
        With ``items``: {"results": [...], "inserted_count": N, "updated_count": N},
        results in the order of ``items``.

    Example:
        # Natural-key upsert
        await db_upsert(
            "orders",
            filter={"order_id": "ORD-001"},
            update={"status": "shipped"},
            insert_only={"source": "etl"},
        )

        # Many documents in one call
        await db_upsert("orders", items=[
            {"filter": {"order_id": "ORD-001"}, "update": {"status": "shipped"}},
            {"filter": {"order_id": "ORD-002"}, "update": {"status": "pending"}},
        ])
    """
    raise RuntimeError(
        "db_upsert will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def db_delete(
    collection: str,
    filter: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Delete documents matching a filter from a database collection.

    A non-empty filter is required to prevent accidental full-collection deletion.

    Args:
        collection: Collection name.
        filter: JSON filter dict. Must not be empty.

    Returns:
        {"deleted_ids": [...], "deleted_count": N}

    Example:
        result = await db_delete("orders", {"status": "cancelled", "order_id": "ORD-001"})
    """
    raise RuntimeError(
        "db_delete will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def db_count(
    collection: str,
    filter: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Count documents in a database collection.

    Args:
        collection: Collection name.
        filter: Optional JSON filter dict. Counts all documents if omitted.

    Returns:
        {"count": N}

    Example:
        result = await db_count("orders", {"status": "active"})
        print(f"Active orders: {result['count']}")
    """
    raise RuntimeError(
        "db_count will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def db_list_collections() -> Dict[str, Any]:
    """
    List all database collections in the current environment.

    Returns:
        {"collections": [{"name": ..., "document_count": ..., "size_bytes": ...}], "total": N}

    Example:
        result = await db_list_collections()
        for col in result["collections"]:
            print(f"{col['name']}: {col['document_count']} documents")
    """
    raise RuntimeError(
        "db_list_collections will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def file_list(
    folder: str = "",
    recursive: bool = False,
    filter: Optional[Dict[str, Any]] = None,
    scope: Literal["all", "session", "run"] = "all",
    sort: Optional[Dict[str, int]] = None,
    limit: int = 100,
    skip: int = 0,
) -> Dict[str, Any]:
    """
    List files and subfolders in a project files folder.

    Args:
        folder: Folder path such as "invoices/2026". Empty for the root.
        recursive: Include files in all subfolders instead of listing subfolders.
        filter: Filter on metadata with the db_find operators. System fields:
                _name, _path, _folder, _mime_type, _size, _source, _agent,
                _run_id, _session_id, _created_at, _updated_at.
        scope: "session" or "run" keeps only files written in the current session or run.
        sort: Sort dict. 1 = ascending, -1 = descending. Default {"_name": 1}.
        limit: Max files to return (default 100, max 1000).
        skip: Files to skip for pagination.

    Returns:
        {"folder": ..., "folders": [...], "files": [...], "count": N, "total": matching files across all pages}

    Example:
        result = await file_list("invoices", recursive=True, filter={"status": "pending"})
    """
    raise RuntimeError(
        "file_list will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def file_read_text(
    path: str,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    ranges: Optional[List[List[int]]] = None,
    cursor: Optional[str] = None,
) -> Dict[str, Any]:
    """Read UTF-8 sections with their original line endings and the version to pass to file_patch.

    Lines start at one and both endpoints are inclusive. Supply start_line and end_line or
    ordered, non-overlapping ranges like [[1, 25], [61, 90]]. Repeat with next_cursor to continue.
    """
    raise RuntimeError("file_read_text is available when testing with the connic CLI or deploying.")


async def file_search(
    query: str,
    folder: str = "",
    include: Optional[str] = None,
    exclude: Optional[str] = None,
    recursive: bool = True,
    case_sensitive: bool = False,
    context_lines: int = 0,
    limit: int = 30,
    filter: Optional[Dict[str, Any]] = None,
    scope: Literal["all", "session", "run"] = "all",
    cursor: Optional[str] = None,
) -> Dict[str, Any]:
    """Search UTF-8 files for literal text, optionally restricting paths with include and exclude globs.

    Each matching line includes its path, version, line, column and requested context.
    Repeat the query with next_cursor until complete is true.
    """
    raise RuntimeError("file_search is available when testing with the connic CLI or deploying.")


async def file_patch(path: str, expected_version: str, edits: List[Dict[str, str]]) -> Dict[str, Any]:
    """Apply exact replacements atomically to the version returned by file_read_text or file_search.

    Each {"old_text": "...", "new_text": "..."} must identify one unique, non-overlapping
    occurrence in the original UTF-8 file. Both file versions must fit in 16 MiB.
    """
    raise RuntimeError("file_patch is available when testing with the connic CLI or deploying.")


async def file_read(path: str) -> Dict[str, Any]:
    """
    Read a file from project files.

    Args:
        path: File path such as "invoices/2026/acme.pdf".

    Returns:
        {"file": {...}, "content": bytes} for every file type, or {"error": "..."}.

    Example:
        result = await file_read("reports/summary.md")
        text = result["content"].decode("utf-8")
    """
    raise RuntimeError(
        "file_read will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def file_write(
    path: str,
    content: Union[str, bytes, None] = None,
    mime_type: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
    input_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Write a file to project files. Missing folders are created.

    Args:
        path: File path such as "reports/2026/summary.md".
        content: Text content, or bytes for binary files such as PDFs or images.
        mime_type: Content type. Defaults to the attached file's type with input_file,
                   else guessed from the file name.
        metadata: Custom fields to filter on later, e.g. {"status": "pending"}.
                  Keys must not start with "_".
        overwrite: Set to True to replace an existing file. Under access.files, creating
                   a file requires write. Replacing one also requires read and update.
                   If the path is taken, the new file gets a numbered name such as
                   "summary (2).md" when overwrite is False or the agent can't
                   read the existing file.
        input_file: Save a file attached to the run input instead of content:
                    its name or number, such as "invoice.pdf" or "2".

    Returns:
        The stored file's metadata, including the final _path.

    Example:
        result = await file_write("reports/summary.md", "# Summary", metadata={"status": "draft"})
        result = await file_write("invoices/acme.pdf", input_file="invoice.pdf")
    """
    raise RuntimeError(
        "file_write will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def file_update(
    path: str,
    new_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Move or rename a file or folder, or update a file's metadata.

    Args:
        path: Path of the file or folder.
        new_path: New path. Moving a folder moves everything in it.
        metadata: Fields to merge into the file's metadata. A null value removes the field.

    Returns:
        {"moved": N, "file": {...}} for a file, {"moved": N, "folder": "..."} for a folder.

    Example:
        await file_update("inbox/acme.pdf", new_path="done/acme.pdf", metadata={"status": "processed"})
    """
    raise RuntimeError(
        "file_update will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def file_delete(path: str, recursive: bool = False) -> Dict[str, Any]:
    """
    Delete a file, or a folder and everything in it.

    Args:
        path: Path of the file or folder.
        recursive: Required to delete a folder.

    Returns:
        {"deleted": N}

    Example:
        await file_delete("tmp", recursive=True)
    """
    raise RuntimeError(
        "file_delete will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def file_share_link(paths: List[str]) -> Dict[str, Any]:
    """
    Create links anyone can open to download files, e.g. to send a report by email or chat.

    A link works until the environment's share link lifetime ends (30 days unless
    changed), it is revoked, or the file is replaced or deleted. Sharing the same
    file again within a day returns the same link.

    Args:
        paths: Up to 50 file paths such as ["reports/2026/summary.pdf"].

    Returns:
        {"links": [{"path": ..., "url": ..., "expires_at": ...}]}

    Example:
        result = await file_share_link(["reports/2026/summary.pdf"])
    """
    raise RuntimeError(
        "file_share_link will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def app_list_instances(
    app: str, search: Optional[str] = None, filter: Optional[Dict[str, Any]] = None,
    limit: int = 50, cursor: Optional[str] = None,
) -> Dict[str, Any]:
    """Find readable instances by title or ID and exact metadata fields. Returns instances and next_cursor."""
    raise RuntimeError("app_list_instances is available through the connic CLI or after deployment.")


async def app_open(app: str, instance: str, folder: str, version: Optional[int] = None) -> Dict[str, Any]:
    """Copy the current or a selected revision into a new Files folder for editing.

    Returns folder, instance, title, source_version and current_version. Publishing
    this folder in the same run uses that instance and current_version automatically.
    """
    raise RuntimeError("app_open is available through the connic CLI or after deployment.")


async def app_list_revisions(
    app: str, instance: str, limit: int = 50, cursor: Optional[str] = None,
) -> Dict[str, Any]:
    """List an instance's revisions. Returns current_version, revisions and next_cursor."""
    raise RuntimeError("app_list_revisions is available through the connic CLI or after deployment.")


async def app_publish(
    app: str, folder: str, instance: Optional[str] = None, expected_version: Optional[int] = None,
    title: Optional[str] = None, summary: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Publish a folder of static files as an instance of an app, or update an instance.

    The folder needs an index.html at its top. Declare the app under apps. Use
    access.apps to control who can create and update instances.

    Args:
        app: Key of an app listed under apps in the agent's YAML.
        folder: Folder in Files with the instance's files, such as "drafts/q3-report".
        instance: ID of an instance of the same app to replace with the folder's files. Its URL stays the same.
        expected_version: The live version when editing began. app_open supplies it for this run.
        title: Name of the instance in search results.
        summary: What changed in this revision.
        metadata: Instance metadata to add or change, subject to access.apps rules.

    Returns:
        {"instance": ..., "url": ..., "version": ..., "expires_at": ...}, plus "embed_url" when the
        app's entry sets user and the run's context holds one.

    Example:
        result = await app_publish("reports", "drafts/q3-report")
    """
    raise RuntimeError(
        "app_publish will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def app_restore(app: str, instance: str, version: int, expected_version: int) -> Dict[str, Any]:
    """Publish a previous revision again at the same URL if expected_version is still live."""
    raise RuntimeError("app_restore is available through the connic CLI or after deployment.")


async def app_delete(app: str, instance: str, expected_version: int) -> Dict[str, Any]:
    """Remove an instance, all its revisions and its embed links if expected_version is still live."""
    raise RuntimeError("app_delete is available through the connic CLI or after deployment.")


async def app_embed_link(
    app: str,
    user: Union[str, Dict[str, Any]],
    instance: Optional[str] = None,
    expires_in_days: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Create a link that opens an app, or one of its instances, signed in as ``user``, also inside an iframe.

    Works for apps listed under apps in the agent's YAML. Links to an instance last as long as the
    instance, links to the whole app 30 days, unless ``expires_in_days`` says otherwise.

    Args:
        app: Key of an app listed under apps in the agent's YAML.
        user: The end user's ID, or {"id": ..., "email": ..., "name": ..., "groups": [...]}.
        instance: ID of one of the app's instances; the link then opens only that instance.
        expires_in_days: Days the link works.

    Returns:
        {"url": ..., "expires_at": ...}

    Example:
        link = await app_embed_link("reports", {"id": "u_42", "email": "ana@example.com"}, instance=result["instance"])
    """
    raise RuntimeError(
        "app_embed_link will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


async def user_credential(name: str, user: str, rejected: Optional[str] = None) -> Optional[str]:
    """
    Get an end user's current token from one of the environment's user credentials.

    Works for OAuth sign-in and API token credentials alike; OAuth tokens that expire soon are
    refreshed first. Traces mask the returned token.

    Args:
        name: Name of the user credential, as set under Settings > User Credentials & Passkeys.
        user: The end user's ID, the same ID their token was stored under.
        rejected: The token the service just rejected (for example with HTTP 401). connic then
            refreshes an OAuth token, or deletes a pasted one so the user connects again.

    Returns:
        The token, or None when the user has not connected or the token has expired.

    Example:
        token = await user_credential("sisense", context["user_id"])
        if token is None:
            return {"error": "Connect your Sisense account first."}
    """
    raise RuntimeError(
        "user_credential will be auto-injected when testing using the connic CLI or deploying. "
        "Run 'connic test' to test your agents with predefined tools."
    )


# All available predefined tools
__all__ = [
    "trigger_agent",
    "trigger_agent_at",
    "connector",
    "send_connector",
    "record_cost",
    "retrieval_query",
    "retrieval_store",
    "retrieval_delete",
    "retrieval_list_namespaces",
    "web_search",
    "web_read_page",
    "web_browser_open",
    "web_browser_observe",
    "web_browser_read",
    "web_browser_act",
    "web_browser_close",
    "web_browser_screenshot",
    "web_browser_mouse",
    "web_browser_tabs",
    "web_browser_dialog",
    "web_browser_eval",
    "web_browser_console",
    "web_browser_network",
    "web_browser_upload",
    "web_browser_download",
    "web_browser_pdf",
    # Database tools
    "db_find",
    "db_insert",
    "db_update",
    "db_upsert",
    "db_delete",
    "db_count",
    "db_list_collections",
    # File tools
    "file_list",
    "file_patch",
    "file_read",
    "file_read_text",
    "file_search",
    "file_write",
    "file_update",
    "file_delete",
    "file_share_link",
    # App tools
    "app_publish",
    "app_list_instances",
    "app_open",
    "app_list_revisions",
    "app_restore",
    "app_delete",
    "app_embed_link",
    # Credential tools
    "user_credential",
]
