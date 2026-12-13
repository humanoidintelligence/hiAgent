"""A fake ``codex app-server --stdio`` for tests. Behaviour comes from FAKE_CODEX_SCRIPT.

Scripts (comma-separated steps, one per turn or tool reply):
  call:<tool>   ask the host to run <tool> (item/tool/call) with {"x": 1}
  end           complete the turn without a tool call
  overload      fail the turn with serverOverloaded
  hang          do nothing (the host must time out or cancel)
  approval      send an approval request (out of scope)
The log of received messages is appended to FAKE_CODEX_LOG as JSON lines.
"""
import json
import os
import sys
import time

steps = os.environ.get("FAKE_CODEX_SCRIPT", "call:robot_act").split(",")
log_path = os.environ.get("FAKE_CODEX_LOG")
with open(os.environ["FAKE_CODEX_ARGV"], "w") as f:
    json.dump(sys.argv[1:], f)
turn_no = 0
call_no = 0
server_id = 1000
tokens = 0


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def log(message):
    if log_path:
        with open(log_path, "a") as f:
            f.write(json.dumps(message) + "\n")


def next_step(turn_id):
    global call_no, server_id, tokens
    step = steps.pop(0) if steps else "hang"
    tokens += 100
    send({"method": "thread/tokenUsage/updated", "params": {"threadId": "th_1", "tokenUsage": {
        "total": {"inputTokens": tokens, "outputTokens": tokens // 10,
                  "cachedInputTokens": tokens // 2}}}})
    if step.startswith("call:"):
        call_no += 1
        server_id += 1
        send({"id": server_id, "method": "item/tool/call", "params": {
            "threadId": "th_1", "turnId": turn_id, "callId": f"c{call_no}",
            "tool": step[5:], "arguments": {"x": call_no}}})
    elif step == "end":
        send({"method": "item/completed", "params": {"threadId": "th_1", "turnId": turn_id,
              "item": {"type": "agentMessage", "text": "thinking aloud"}}})
        send({"method": "turn/completed", "params": {"threadId": "th_1",
              "turn": {"id": turn_id, "status": "completed"}}})
    elif step == "overload":
        send({"method": "turn/completed", "params": {"threadId": "th_1", "turn": {
            "id": turn_id, "status": "failed", "error": {"codexErrorInfo": "serverOverloaded"}}}})
    elif step == "approval":
        server_id += 1
        send({"id": server_id, "method": "execCommandApproval", "params": {"threadId": "th_1"}})


current_turn = None
for line in sys.stdin:
    message = json.loads(line)
    log(message)
    method = message.get("method")
    if method == "initialize":
        send({"id": message["id"], "result": {"userAgent": "fake"}})
    elif method == "thread/start":
        p = message["params"]
        send({"id": message["id"], "result": {"thread": {"id": "th_1"}, "model": p["model"],
              "modelProvider": p["modelProvider"], "reasoningEffort": "high"}})
    elif method == "turn/start":
        turn_no += 1
        current_turn = f"turn_{turn_no}"
        send({"id": message["id"], "result": {"turn": {"id": current_turn}}})
        next_step(current_turn)
    elif "result" in message and "id" in message:  # a reply to our tool call
        next_step(current_turn)
    elif method == "initialized":
        pass
time.sleep(0.1)
