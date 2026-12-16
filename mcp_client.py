import json
import requests

MCP_URL = "https://learn.microsoft.com/api/mcp"
MCP_HEADERS_BASE = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}




def _parse_sse(text: str) -> dict:
    """
    MCP streamable_http responses come as Server-Sent Events (SSE).
    Extract the JSON payload from the 'data:' line.
    Falls back to plain JSON parse if the response isn't SSE.
    """
    for line in text.splitlines():
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload:
                return json.loads(payload)
    return json.loads(text)

# initialize (handshake)
def mcp_initialize() -> str | None:
    """Handshake. Returns session_id if the server issues one."""
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "python-client", "version": "0.1"},
        },
    }
    resp = requests.post(MCP_URL, headers=MCP_HEADERS_BASE, json=body, timeout=30)
    resp.raise_for_status()
    sid = resp.headers.get("Mcp-Session-Id")
    print(f"[MCP] initialized. session: {sid}")
    return sid

# what tools the server exposes.
def mcp_call_tool(session_id: str | None, tool_name: str, arguments: dict) -> dict:
    """Call a tool by name with its arguments. Returns parsed JSON-RPC result."""
    headers = {**MCP_HEADERS_BASE}
    if session_id:
        headers["Mcp-Session-Id"] = session_id

    body = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    resp = requests.post(MCP_URL, headers=headers, json=body, timeout=60)
    resp.raise_for_status()
    return _parse_sse(resp.text)


# calling respective tools 
def fetch_mcp_docs(query: str) -> list[dict]:
    """Full flow: initialize, then call microsoft_docs_search with the given query."""
    sid = mcp_initialize()
    result = mcp_call_tool(sid, "microsoft_docs_search", {"query": query})

    entries = (
        result.get("result", {})
              .get("structuredContent", {})
              .get("results", [])
    )

    docs = [
        {
            "title":   e.get("title", "Untitled"),
            "url":     e.get("contentUrl", ""),
            "content": e.get("content", ""),
        }
        for e in entries if e.get("content")
    ]
    print(f"[MCP] fetched {len(docs)} docs")
    return docs