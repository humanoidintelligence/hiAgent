"""A stand-in stdio MCP server shaped like a desktop-control server, for tests.

Offers ``desktop_observe`` (a small PNG plus a JSON metadata text block) and ``desktop_act`` (one
action object). An action whose ``click`` target query is ``"delete"`` is refused with an error
result, the way a desktop server refuses a destructive action; ``"review"`` is held for a local
confirmation and reported as ``reviewing``. If ``FAKE_MCP_PID_FILE`` is set, the server writes its
process id there so a test can check the process is gone after the client closes.
"""
import base64
import json
import os

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8Dw"
                       "HwAFBQIAX8jx0gAAAABJRU5ErkJggg==")

if os.environ.get("FAKE_MCP_PID_FILE"):
    with open(os.environ["FAKE_MCP_PID_FILE"], "w") as f:
        f.write(str(os.getpid()))

server = MCPServer("fake-desktop")
state = {"observation_id": 0}


@server.tool(description="Capture a PNG of the desktop.")
def desktop_observe() -> list:
    state["observation_id"] += 1
    meta = {"observation_id": state["observation_id"], "width": 1, "height": 1}
    return [json.dumps(meta), Image(data=PNG, format="png")]


@server.tool(description="Submit one action.")
def desktop_act(action: dict) -> str:
    target = (action.get("click") or {}).get("target") or {}
    if target.get("query") == "delete":
        raise ToolError(json.dumps({"status": "failed", "reason": "confirmation cancelled"}))
    if target.get("query") == "review":
        return json.dumps({"status": "reviewing", "review_id": 1, "reason": "needs confirm"})
    return json.dumps({"status": "executed", "observation_id": state["observation_id"]})


if __name__ == "__main__":
    server.run()
