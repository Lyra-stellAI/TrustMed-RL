"""standin_search.py <port> -- a fake search server for testing the launcher with no corpus (never a result).

Answers POST /retrieve the way the environment reads it ({"result": [{"evidence_text": "<information>..."}]}) with
one fixed, clearly marked text, and GET /health. Binds 127.0.0.1 only. Stop it with Ctrl-C or by killing it.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):                                   # noqa: N802
        self._send({"status": "ok", "standin": True})

    def do_POST(self):                                  # noqa: N802
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        query = (req.get("queries") or [""])[0]
        text = ("<information>\n[STAND-IN SEARCH RESULT, not literature] Query: " + query +
                "\nDoc 1 (Title: placeholder) This text stands in for retrieved evidence in a launcher test.\n"
                "</information>")
        self._send({"result": [{"evidence_text": text, "excluded": 0, "errors": []}]})

    def log_message(self, *args):                       # quiet
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
