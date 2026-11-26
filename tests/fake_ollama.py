"""A tiny fake Ollama server for PROTOCOL tests only (JSON mode, retries, fallbacks).
It proves the LLM code paths run and degrade safely; it says NOTHING about real model quality."""
import ast
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class State:
    fail_first_json = False
    calls = 0


def _reply(user: str) -> str:
    State.calls += 1
    if "CONTEXT PASSAGES" in user:
        m = re.search(r"\[1\] source=\S+ page=\d+: (.+)", user)
        return json.dumps({"refused": False, "answer": (m.group(1) if m else "x")[:300], "citations": [1]})
    if "FACTS (order is arbitrary)" in user:
        facts = ast.literal_eval(re.search(r"FACTS \(order is arbitrary\): (\[.*?\])\n", user, re.S).group(1))
        return json.dumps({"verdicts": [True] * len(facts)})
    if "Rewrite the question" in user or user.startswith("QUESTION:"):
        return json.dumps({"question": "Could you describe the relevant rule in other words?"})
    if "SOURCE DOCUMENT" in user:
        return json.dumps({"question": "What rule applies in this section of the document?"})
    if '"topics"' in user:
        return json.dumps({"topics": ["policy coverage"]})
    if '"scope"' in user:
        return json.dumps({"scope": "Answer from documents", "audience": "staff", "tone": "concise",
                           "must_answer": ["policies"], "must_refuse": ["gossip"]})
    if "SCOPE:" in user:
        return json.dumps({"system_prompt": "You are a careful document assistant."})
    return json.dumps({"note": "ok"})


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"models": [{"name": "fake:1b"}]})

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(n))
        user = body["messages"][-1]["content"]
        if State.fail_first_json:
            State.fail_first_json = False
            return self._send({"message": {"content": "this is not json"}})
        self._send({"message": {"content": _reply(user)}})


def start():
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"
